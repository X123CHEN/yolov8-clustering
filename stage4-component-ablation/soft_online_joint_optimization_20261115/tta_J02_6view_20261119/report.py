"""Compare J02 six-view predictions with its original single-view results."""
import csv
from common import SUITE,read,write

METRICS = ['voc_map50','coco_map50','coco_map50_95']


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def save_csv(path,items):
    with path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(items[0]));writer.writeheader();writer.writerows(items)


def main():
    manifest = read(SUITE/'run_manifest.json');state = read(SUITE/'status.json')
    domains = manifest['domains'];baseline = {r['domain']:r for r in rows(SUITE/'baseline/summary.csv')}
    actual = {}
    for gpu in manifest['assignments']:
        shard = SUITE/'shards'/f'gpu{gpu}'
        if (shard/'completion.json').exists():
            actual.update({r['domain']:r for r in rows(shard/'summary.csv')})
    complete = set(actual)==set(domains)
    comparisons = []
    for split,selected in [('all7',domains),('source3',domains[:3]),('target4',domains[3:])]:
        row = dict(split=split,selected_epoch=30)
        for metric in METRICS:
            old = sum(float(baseline[d][metric]) for d in selected)/len(selected)
            new = sum(float(actual[d][metric]) for d in selected)/len(selected) if complete else None
            row.update({f'baseline_{metric}':old,f'tta_{metric}':new,
                        f'{metric}_delta_pp':None if new is None else (new-old)*100})
        comparisons.append(row)
    per_domain = []
    for domain in domains:
        row = dict(domain=domain,images=int(baseline[domain]['images']))
        for metric in METRICS:
            old = float(baseline[domain][metric])
            new = float(actual[domain][metric]) if domain in actual else None
            row.update({f'baseline_{metric}':old,f'tta_{metric}':new,
                        f'{metric}_delta_pp':None if new is None else (new-old)*100})
        per_domain.append(row)
    save_csv(SUITE/'comparison.csv',comparisons)
    save_csv(SUITE/'per_domain_comparison.csv',per_domain)
    if complete:
        save_csv(SUITE/'testing_summary.csv',[actual[d] for d in domains])
    def value(v):
        return '待完成' if v is None else f'{100*v:.6f}'
    def delta(v):
        return '待完成' if v is None else f'{v:+.6f}'
    text = ['# J02六视图TTA七域对照','',
            '同一第30轮best检测EMA；512/640/768×正常/水平翻转，共6视图，合并候选后统一类别NMS。',
            f"状态：{state['phase']}；已完成{len(actual)}/7域。原单视图七域VOC AP50为41.018999%。",'',
            '|集合|无TTA AP50/%|TTA AP50/%|差值/百分点|','|---|---:|---:|---:|']
    for row in comparisons:
        text.append(f"|{row['split']}|{value(row['baseline_voc_map50'])}|{value(row['tta_voc_map50'])}|{delta(row['voc_map50_delta_pp'])}|")
    text += ['', '|测试域|图像数|无TTA AP50/%|TTA AP50/%|差值/百分点|','|---|---:|---:|---:|---:|']
    for row in per_domain:
        text.append(f"|{row['domain']}|{row['images']}|{value(row['baseline_voc_map50'])}|{value(row['tta_voc_map50'])}|{delta(row['voc_map50_delta_pp'])}|")
    text += ['', '|集合|无TTA COCO AP50/%|TTA COCO AP50/%|无TTA COCO AP50:95/%|TTA COCO AP50:95/%|',
             '|---|---:|---:|---:|---:|']
    for row in comparisons:
        text.append(f"|{row['split']}|{value(row['baseline_coco_map50'])}|{value(row['tta_coco_map50'])}|{value(row['baseline_coco_map50_95'])}|{value(row['tta_coco_map50_95'])}|")
    text += ['', '均值均按域等权计算。TTA增加推理计算，原单视图结果保留；本次比较使用同一源选权重，没有参数更新。',
             '逐域预测与指标位于shards/gpu4、gpu5、gpu6，各自evaluation_config.json记录分配域及GPU UUID。',
             '[执行计划](实验计划.md) · [聚合CSV](comparison.csv) · [逐域CSV](per_domain_comparison.csv)','']
    if complete:
        text += [f"并行评估墙钟耗时：{state.get('elapsed_s',0)/60:.2f}分钟。",'']
    (SUITE/'测试结果.md').write_text('\n'.join(text))
    write(SUITE/'result_summary.json',dict(complete=complete,domains_completed=len(actual),
                                          comparison=comparisons,per_domain=per_domain))


if __name__=='__main__':
    main()
