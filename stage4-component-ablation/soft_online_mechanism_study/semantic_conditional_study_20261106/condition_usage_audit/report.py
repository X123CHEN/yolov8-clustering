"""Summarize paired class-input changes without selecting training parameters."""
import argparse
import csv
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CLASSES, read, write, csv_write
from report_semantics import table


def summarize(output):
    output = Path(output)
    done = read(output / 'completion.json')
    assert done['complete'] and done['source_only'] and not done['unseen_used']
    rows = list(csv.DictReader((output / 'paired_gradients.csv').open()))
    reference = {(int(row['batch']), row['disease']): float(row['image_normalized_ce'])
                 for row in rows if row['condition'] == 'true'}
    summary = []
    for disease in ['all'] + CLASSES:
        for condition in ['true', 'zero', 'cyclic_1', 'cyclic_2', 'cyclic_3']:
            selected = [row for row in rows if row['disease'] == disease and row['condition'] == condition]
            if not selected:
                continue
            rois = sum(int(row['rois']) for row in selected)
            weighted = lambda key: sum(float(row[key]) * int(row['rois']) for row in selected) / rois
            valid = lambda key: [float(row[key]) for row in selected if row[key] != '']
            cosine, ratio = valid('gradient_cosine'), valid('gradient_norm_ratio')
            summary.append(dict(condition=condition, disease=disease, rois=rois, batches=len(selected),
                mean_image_normalized_ce=sum(float(row['image_normalized_ce']) for row in selected) / done['batches'],
                mean_ce_delta=sum(float(row['image_normalized_ce']) - reference[int(row['batch']), disease]
                                  for row in selected) / done['batches'],
                roi_mean_probability_l1=weighted('mean_probability_l1'), roi_mean_js=weighted('mean_js'),
                roi_domain_flip_rate=weighted('predicted_domain_flip_rate'),
                median_batch_gradient_cosine=statistics.median(cosine) if cosine else None,
                valid_cosine_batches=len(cosine),
                median_batch_gradient_norm_ratio=statistics.median(ratio) if ratio else None))
    csv_write(output / 'summary.csv', summary)
    title = '# 类别条件输入配对诊断' if not done['smoke_check'] else '# 类别条件输入诊断实现检查'
    parts = [title, '',
        f"配对Student与条件判别器来自第{done['checkpoint_epoch']}轮；使用的目标最后刷新于第{done['last_refresh_epoch']}轮。"
        f"固定96张源训练图像、8个batch，无增强eval模式、GRL=1，未更新优化器。", '']
    if done['smoke_check']:
        parts += ['本次读取短检查快照，仅验证诊断实现；表中数值不是正式C01研究结果。', '']
    parts += [table(['条件', 'ROI数', 'CE', 'CE差', '概率L1', 'JS', '域预测翻转率', '批梯度余弦中位数', '批梯度范数比中位数'],
        [[r['condition'], r['rois'], f"{r['mean_image_normalized_ce']:.7g}", f"{r['mean_ce_delta']:+.7g}",
          f"{r['roi_mean_probability_l1']:.7g}", f"{r['roi_mean_js']:.7g}", f"{r['roi_domain_flip_rate']:.7g}",
          f"{r['median_batch_gradient_cosine']:.7g}" if r['median_batch_gradient_cosine'] is not None else '缺失',
          f"{r['median_batch_gradient_norm_ratio']:.7g}" if r['median_batch_gradient_norm_ratio'] is not None else '缺失']
         for r in summary if r['disease'] == 'all']), '',
        '真实类别条件为参照；zero为全零条件，cyclic_1/2/3为类别编号分别循环平移1/2/3。'
        '概率变化按ROI数加权；CE保留原图像内平均与batch平均；类别CE为总损失中的贡献，不是该类别单独归一化损失。'
        '梯度余弦和范数比分别计算后报告批中位数，不能由此还原总梯度向量。完整逐类指标见summary.csv。', '',
        '## 解释范围', '',
        '本诊断只检查同模型、同前向特征下类别输入的即时作用，不能归因训练收益。'
        '输出或梯度对条件敏感不证明类别信息受到保护，也不证明对齐方向改善检测；'
        '全零与错误类别包含偏离训练条件分布的影响。此处使用配对Student和辅助判别器，'
        '检测指标与源特征线性探针使用检测EMA，二者不是同一权重。', '',
        '96张图像来自预先固定的源训练标定样本，不是独立泛化测试。该结果不用于调权重或挑checkpoint，'
        '也不代替从头训练的匹配无条件ROI对照。逐ROI概率和逐批逐类梯度均保留。', '']
    (output / '诊断结果.md').write_text('\n'.join(parts))
    write(output / 'summary.json', dict(complete=True, smoke_check=done['smoke_check'],
        checkpoint=done['checkpoint'], checkpoint_epoch=done['checkpoint_epoch'], source_only=True,
        summary_csv=str(output / 'summary.csv'), report=str(output / '诊断结果.md')))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    summarize(parser.parse_args().output)
