"""Summarize completed E/F results, per-domain changes, and refresh trajectories."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def csv_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    suite = Path(sys.argv[1]).resolve()
    output = suite / 'analysis_20261018'
    output.mkdir(exist_ok=True)
    names = ('E_original_D', 'F_original_D_center_teacher_EMA')
    scores = {r['experiment']: r for r in csv_rows(suite / 'comparison.csv')}
    domain_rows = csv_rows(suite / 'domain_metrics.csv')
    by_domain = {name: {r['domain']: r for r in domain_rows if r['experiment'] == name} for name in names}
    epochs = {name: csv_rows(suite / name / 'metrics/metrics_epoch.csv') for name in names}
    refresh = {name: [json.loads(line) for line in (suite / name / 'domain_cache/refresh_metrics.jsonl').read_text().splitlines()] for name in names}
    selected = {name: json.loads((suite / name / 'best_checkpoint.json').read_text()) for name in names}
    metrics = ('all_voc_map50', 'target_voc_map50', 'source_voc_map50', 'target_coco_map50', 'target_coco_map50_95')
    differences = {key: 100 * (float(scores[names[1]][key]) - float(scores[names[0]][key])) for key in metrics}
    domains = list(by_domain[names[0]])
    deltas = []
    for domain in domains:
        left, right = by_domain[names[0]][domain], by_domain[names[1]][domain]
        deltas.append(dict(domain=domain, E_voc_percent=float(left['voc_map50']) * 100,
                           F_voc_percent=float(right['voc_map50']) * 100,
                           delta_voc_pp=100 * (float(right['voc_map50']) - float(left['voc_map50'])),
                           delta_coco50_pp=100 * (float(right['coco_map50']) - float(left['coco_map50'])),
                           delta_coco5095_pp=100 * (float(right['coco_map50_95']) - float(left['coco_map50_95']))))
    loss_fields = ('train_loss', 'val_loss', 'loss_yolo', 'loss_triplet', 'loss_generator')
    first_differences = {field: next((i + 1 for i, (a, b) in enumerate(zip(epochs[names[0]], epochs[names[1]])) if a[field] != b[field]), None) for field in loss_fields}
    summary = dict(differences_pp=differences, domain_changes=deltas,
                   first_different_epoch=first_differences, selected_checkpoints=selected)
    (output / 'analysis_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    with (output / 'per_domain_differences.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(deltas[0]))
        writer.writeheader()
        writer.writerows(deltas)

    colors = ('#3976a8', '#d47b30')
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    keys = ('source_voc_map50', 'target_voc_map50', 'all_voc_map50')
    x = np.arange(3)
    for i, name in enumerate(names):
        values = [100 * float(scores[name][key]) for key in keys]
        bars = axes[0, 0].bar(x + (i - .5) * .34, values, .34, color=colors[i], label='E: original D' if i == 0 else 'F: center + teacher EMA')
        axes[0, 0].bar_label(bars, fmt='%.2f', fontsize=9, padding=3)
    axes[0, 0].set(xticks=x, xticklabels=['Source 3', 'Unseen 4', 'All 7'], ylabel='VOC AP50 (%)', ylim=(0, 68), title='Detection performance (seed 11)')
    axes[0, 0].legend(fontsize=9, loc='upper right')
    labels = ['Japan', 'India', 'USA', 'Norway', 'Czech', 'China-Drone', 'China-MotorBike']
    values = [row['delta_voc_pp'] for row in deltas]
    bars = axes[0, 1].barh(labels, values, color=['#2e8b78' if value > 0 else '#bb6464' for value in values])
    axes[0, 1].axvline(0, color='black', linewidth=.7)
    axes[0, 1].bar_label(bars, fmt='%+.3f', padding=3, fontsize=9)
    axes[0, 1].invert_yaxis()
    axes[0, 1].set(xlim=(-1.8, 2.), xlabel='F - E (percentage points)', title='Per-domain VOC AP50 change')
    axes[0, 1].axhline(2.5, color='grey', linestyle=':', linewidth=.8)
    for i, name in enumerate(names):
        history = refresh[name]
        axes[1, 0].plot([r['completed_epochs'] for r in history], [100 * r['hard_assignment_change_rate'] for r in history], marker='o', markersize=3, color=colors[i], label='E' if i == 0 else 'F')
        history = [r for r in epochs[name] if int(r['epoch']) >= 10]
        axes[1, 1].plot([int(r['epoch']) for r in history], [float(r['val_loss']) for r in history], color=colors[i], label='E' if i == 0 else 'F')
    axes[1, 0].set(xlabel='Completed epochs at refresh', ylabel='Changed hard assignments (%)', title='Label changes relative to the previous cache')
    axes[1, 1].set(xlabel='Epoch', ylabel='Source validation detection loss', title='Checkpoint selection (epochs 10-100)')
    for ax in axes[1]:
        ax.axvline(26, color='grey', linestyle='--', linewidth=1, label='Selected checkpoint: 26')
        ax.legend(fontsize=9)
    for ax in axes.flat:
        ax.grid(axis='y', alpha=.18)
        ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(output / 'results_and_diagnostics.png', dpi=180)
    fig.savefig(output / 'results_and_diagnostics.pdf')
    plt.close(fig)

    class_change = {}
    for domain in domains[3:]:
        classes = [json.loads((suite / name / 'testing' / domain / 'metrics.json').read_text())['voc']['per_class'] for name in names]
        class_change[domain] = {key: 100 * (classes[1][key]['ap50'] - classes[0][key]['ap50']) for key in classes[0] if classes[0][key]['ap50'] is not None and classes[1][key]['ap50'] is not None}
    lines = ['# 原版 D 与双 EMA 实验结果分析', '',
             '两组均已完成100轮训练及七域9,433张图片测试；以下差分均为F−E，单位为百分点。E为原版软中心/动态温度方法，F额外使用中心EMA与浅层Teacher EMA。', '',
             '## 检测结果', '',
             '| 指标 | E/% | F/% | F−E/pp |', '|---|---:|---:|---:|']
    titles = ('七域 VOC AP50', '未见四域 VOC AP50', '源三域 VOC AP50', '未见四域 COCO AP50', '未见四域 COCO AP50:95')
    for key, title in zip(metrics, titles):
        lines.append(f'| {title} | {100 * float(scores[names[0]][key]):.4f} | {100 * float(scores[names[1]][key]):.4f} | {differences[key]:+.4f} |')
    lines += ['', 'F表现为源域与未见域之间的性能取舍：按预先约定的七域VOC主指标，E更高；未见四域的VOC和两项COCO指标均由F取得更高均值。该结果支持继续验证F的泛化潜力，尚不支持宣布F全面优于E。', '',
              '| 域 | E VOC/% | F VOC/% | F−E/pp |', '|---|---:|---:|---:|']
    for row in deltas:
        lines.append(f'| {row["domain"]} | {row["E_voc_percent"]:.4f} | {row["F_voc_percent"]:.4f} | {row["delta_voc_pp"]:+.4f} |')
    lines += ['', f'未见域中3升1降，China-Drone贡献最大（+1.4345 pp），其中D40类别AP增加{class_change["new_China_Drone"]["D40"]:.4f} pp；Czech四类AP均下降，域均值下降0.7741 pp。收益并非所有目标域一致改善。', '',
              '## 训练与聚类诊断', '',
              '两组前10轮的训练总loss、检测loss、Triplet loss、域loss及源验证loss逐轮一致，首次差异均发生在第11轮，即首次聚类刷新之后。两组都由最低源验证检测loss选择第26轮权重。', '',
              '所选权重仅受到完成10、15、20、25轮后的4次刷新影响。后续刷新日志用于说明训练行为，不能用来解释第26轮权重的测试收益。', '',
              '| 刷新完成轮数 | E标签变化率/% | F标签变化率/% | E软目标熵 | F软目标熵 |', '|---:|---:|---:|---:|---:|']
    for a, b in zip(refresh[names[0]], refresh[names[1]]):
        if a['completed_epochs'] in (10, 15, 20, 25, 95):
            lines.append(f'| {a["completed_epochs"]} | {100*a["hard_assignment_change_rate"]:.4f} | {100*b["hard_assignment_change_rate"]:.4f} | {a["mean_entropy"]:.4f} | {b["mean_entropy"]:.4f} |')
    lines += ['', 'F首次刷新时中心位移较小，但标签变化率更大；前4次刷新标签变化率的算术均值，E约5.43%、F约8.46%。不能把中心EMA的参数平滑直接等同于伪域标签更稳定。第30轮以后F的平均标签变化率较低，但发生在所选权重之后。', '',
              '两组18次刷新均保留两个非空簇，中心间距约10或以上，平均最大归属概率约0.72；未观察到中心合并及软目标整体退化为均匀分布。', '',
              '第26轮日志中的域判别argmax准确率：E约94.80%、F约93.53%，均远高于二类均衡随机参考。该指标相对软目标的argmax计算，不代表模型已达到域不可区分状态。同期首batch的加权域损失/检测损失在feat3输出上的梯度范数比分别约0.0342%和0.0275%；这是局部诊断，不足以据此直接判定对抗权重失效或决定增大权重。', '',
              f'实际训练壁钟：E {float(scores[names[0]]["training_s"])/3600:.2f}小时，F {float(scores[names[1]]["training_s"])/3600:.2f}小时。F增加约1.63小时；运行环境差异尚未隔离，不能将该差额全部归因于EMA计算。', '',
              '## 历史参照与后续实验', '',
              '历史B（Soft＋Fixed）七域VOC为40.9755%、未见四域为27.3903%；当前F分别为40.4225%、27.7110%。历史B与当前批次的确定性后端不同，该对照只作参考，不能据此严格归因组件贡献。', '',
              '建议优先补同一确定性后端的B基线，并补原版D＋仅中心EMA、原版D＋仅Teacher EMA两个缺失对照；与已有E/F组成EMA因素的2×2消融。EMA系数、温度规则和刷新周期保持当前预设值，不使用目标域结果调参。', '',
              '随后对关键方法补seed42、3407的配对运行，报告七域主指标、未见四域均值、逐域结果及配对差分。每个seed仍按源验证loss选权重，保持100轮及既定置信度评估协议。当前结果不支持延长训练作为优先改进；两组最低源验证loss均在第26轮，继续训练到第100轮时该loss已升高。', '',
              '## 结论边界', '',
              '本批只有seed11，0.3658 pp的未见域提升尚未经过跨seed验证；F同时改变中心平滑与特征编码器，不能分别确定两类EMA的贡献。继续保留原始逐域结果及七域主指标，不将未见域均值事后替换为既定主指标。', '',
              '![检测结果与聚类诊断](results_and_diagnostics.png)', '']
    (output / '实验结果分析与后续建议.md').write_text('\n'.join(lines))
    print(output / '实验结果分析与后续建议.md')


if __name__ == '__main__':
    main()
