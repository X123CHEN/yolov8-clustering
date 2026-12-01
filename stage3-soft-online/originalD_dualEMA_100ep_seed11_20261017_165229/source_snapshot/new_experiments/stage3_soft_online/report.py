"""Paired component differences, seven-domain metrics, and online update costs."""
import argparse
import csv
import json
from pathlib import Path

from new_experiments.stage3_soft_online.latent_domain import EXPERIMENTS
from utils.comparison_training import atomic_json

DOMAINS = ('Japan','India','United_States','Norway','new_Czech','new_China_Drone','new_China_MotorBike')


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def read_csv(path):
    if not path.exists():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)


def fmt(value, scale=100):
    return '待完成' if value is None else f'{value*scale:.4f}'


def summarize(suite):
    suite = Path(suite)
    status = read_json(suite/'status.json')
    manifest = read_json(suite/'run_manifest.json')
    rows, details = [], []
    for name,(assignment,update) in EXPERIMENTS.items():
        folder = suite/name
        epochs = read_csv(folder/'metrics/metrics_epoch.csv')
        test = read_csv(folder/'testing/summary.csv')
        done = read_json(folder/'testing/completion.json')
        complete = done.get('domains_completed') == 7 and done.get('images') == 9433 and not done.get('smoke_test')
        values = {row['domain']:row for row in test}
        checkpoint = read_json(folder/'best_checkpoint.json')
        timing = read_json(folder/'timing.json')
        config = read_json(folder/'run_config.json')
        refresh_path = folder/'domain_cache/refresh_metrics.jsonl'
        refresh = [json.loads(line) for line in refresh_path.read_text().splitlines()] if refresh_path.exists() else []
        row = dict(experiment=name,assignment=assignment,center_update=update,
                   gpu=status['jobs'][name]['gpu'],phase=status['jobs'][name]['phase'],seed=11,
                   epochs_completed=len(epochs),selected_epoch=checkpoint.get('epoch'),
                   train_wall_time_s=timing.get('training_s'),test_wall_time_s=timing.get('testing_s'),
                   training_batch_time_s=sum(float(e['train_time_s']) for e in epochs) if epochs else None,
                   source_validation_time_s=sum(float(e['val_time_s']) for e in epochs) if epochs else None,
                   online_refresh_time_s=sum(e['refresh_time_s'] for e in refresh),refresh_count=len(refresh),
                   peak_memory_gb=max(float(e['peak_mem_GB']) for e in epochs) if epochs else None,
                   head_parameters=config.get('head_parameters'),student_parameters=config.get('student_parameters'),
                   total_training_parameters=config.get('total_training_parameters'))
        steps = sum(int(e['steps']) for e in epochs)
        row['mean_train_step_s'] = row['training_batch_time_s']/steps if steps else None
        for metric in ('voc_map50','coco_map50','coco_map50_95'):
            for split,domains in (('source',DOMAINS[:3]),('target',DOMAINS[3:]),('all',DOMAINS)):
                row[f'{split}_{metric}'] = sum(float(values[d][metric]) for d in domains)/len(domains) if complete else None
        rows.append(row)
        for domain in DOMAINS:
            details.append(dict(experiment=name,domain=domain,
                                voc_map50=float(values[domain]['voc_map50']) if complete else None,
                                coco_map50=float(values[domain]['coco_map50']) if complete else None,
                                coco_map50_95=float(values[domain]['coco_map50_95']) if complete else None))
        lines = [f'# {name} 实验结果', '',
                 f'状态：{row["phase"]}；seed11；Unique；已记录 {len(epochs)}/100 轮。', '',
                 f'Assignment：{assignment}；center update：{update}；固定 Stage-2 Triplet 分组。', '',
                 f'最低源验证检测loss对应EMA权重：epoch {checkpoint.get("epoch","待完成")}。', '',
                 f'Online更新次数：{len(refresh)}；累计更新耗时：{row["online_refresh_time_s"]:.3f}秒。', '',
                 '| 测试域 | VOC AP50/% | COCO AP50/% | COCO AP50:95/% |', '|---|---:|---:|---:|']
        for detail in details[-7:]:
            lines.append(f'| {detail["domain"]} | {fmt(detail["voc_map50"])} | {fmt(detail["coco_map50"])} | {fmt(detail["coco_map50_95"])} |')
        lines += ['',f'七域VOC均值：{fmt(row["all_voc_map50"])}%；未见四域VOC均值：{fmt(row["target_voc_map50"])}%。','']
        folder.mkdir(exist_ok=True)
        (folder/'结果分析报告.md').write_text('\n'.join(lines))
    write_csv(suite/'comparison.csv',rows)
    write_csv(suite/'domain_metrics.csv',details)
    differences = []
    by_name = {r['experiment']:r for r in rows}
    for left,right,label in [('B_soft_fixed','A_hard_fixed','Soft under Fixed'),
                             ('C_hard_online','A_hard_fixed','Online under Hard'),
                             ('D_soft_online','C_hard_online','Soft under Online'),
                             ('D_soft_online','B_soft_fixed','Online under Soft'),
                             ('D_soft_online','A_hard_fixed','Joint improvement')]:
        item = dict(comparison=label,left=left,right=right)
        for metric in ('all_voc_map50','target_voc_map50','all_coco_map50','target_coco_map50'):
            a,b = by_name[left][metric],by_name[right][metric]
            item[metric+'_pp'] = (a-b)*100 if a is not None and b is not None else None
        differences.append(item)
    write_csv(suite/'paired_differences.csv',differences)
    lines = ['# Soft / Online 四组实验对比', '',
             '潜在域 K=2、单 K-way、seed11、Unique、100轮、batch12、640输入。', '',
             '四组均从 model_data/yolov8_s.pth 初始化；最低源验证检测loss选择EMA权重。', '',
             '测试沿用第一阶段标准复测和Stage-2 100轮的标准类别置信度协议。主指标为七域等权平均VOC AP50，未见四域与COCO指标单独报告。', '',
             '| 实验 | GPU | 状态 | 轮数 | Avg.7 VOC/% | Unseen Avg.4 VOC/% | Avg.7 COCO/% |',
             '|---|---:|---|---:|---:|---:|---:|']
    audit = manifest.get('reproducibility_audit')
    if audit:
        lines[8:8] = [f'**复现验收：** {audit["notice"]}', '',
                      f'详见[复现审查报告]({audit["report"]})。', '']
    for row in rows:
        lines.append(f'| {row["experiment"]} | {row["gpu"]} | {row["phase"]} | {row["epochs_completed"]} | {fmt(row["all_voc_map50"])} | {fmt(row["target_voc_map50"])} | {fmt(row["all_coco_map50"])} |')
    lines += ['', '| 对比 | Avg.7 VOC变化/pp | Unseen Avg.4 VOC变化/pp |', '|---|---:|---:|']
    for item in differences:
        lines.append(f'| {item["comparison"]} | {fmt(item["all_voc_map50_pp"],1)} | {fmt(item["target_voc_map50_pp"],1)} |')
    lines += ['', '| 实验 | 训练壁钟/h | 测试壁钟/h | Online耗时/h | 更新次数 |', '|---|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f'| {row["experiment"]} | {fmt(row["train_wall_time_s"],1/3600)} | {fmt(row["test_wall_time_s"],1/3600)} | {fmt(row["online_refresh_time_s"],1/3600)} | {row["refresh_count"]} |')
    lines += ['', '训练壁钟包含初始化、训练、聚类更新、源验证、源AP记录和权重保存；训练batch耗时与Online耗时分别保存于comparison.csv。', '',
              '历史参照：', '',
              f'- Stage-2 seed11/100轮潜在域K-way：{manifest["historical_stage2"]}/04_latent_kway_unique。',
              f'- 第一阶段标准复测：{manifest["historical_stage1_standard"]}。',
              '- 历史YOLO baseline为国家Repeat采样的仅检测实验，每轮18,960次图片出现；本轮四组Unique每轮12,742张。该baseline作为历史参照，不属于本轮2×2配对差分。', '',
              '本套件为单个配对seed，不提供多seed均值或显著性结论。','']
    temporary = suite/'四组实验对比报告.md.tmp'
    temporary.write_text('\n'.join(lines)); temporary.replace(suite/'四组实验对比报告.md')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',type=Path,required=True)
    summarize(parser.parse_args().suite)


if __name__ == '__main__':
    main()
