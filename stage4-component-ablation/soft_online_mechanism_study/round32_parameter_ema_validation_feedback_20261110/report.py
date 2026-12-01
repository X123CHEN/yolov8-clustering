"""Summarize finite source-only parameter feedback measurements."""
import csv
import statistics
from common import ROOT, read, write, csv_write


def main():
    rows = []
    for case in ['C08', 'C10']:
        assert read(ROOT/case/'completion.json')['complete']
        batches = list(csv.DictReader((ROOT/case/'parameter_feedback.csv').open()))
        assert len(batches) == 24
        for block in ['all', 'backbone', 'neck_head']:
            subset = [r for r in batches if r['block'] == block]
            dots = [float(r['clipped_marginal_dot']) for r in subset]
            cosines = [float(r['clipped_marginal_cosine']) for r in subset
                       if r['clipped_marginal_cosine']]
            rows.append(dict(case=case, epoch=28, block=block, batches=len(subset),
                 marginal_dot_median=statistics.median(dots),
                 marginal_cosine_median=statistics.median(cosines) if cosines else None,
                 positive_direction_batches=sum(d>0 for d in dots),
                 negative_direction_batches=sum(d<0 for d in dots),
                 marginal_norm_median=statistics.median(float(r['clipped_marginal_norm']) for r in subset),
                 base_dot_median=statistics.median(float(r['clipped_base_dot']) for r in subset),
                 total_dot_median=statistics.median(float(r['clipped_total_dot']) for r in subset)))
    csv_write(ROOT/'summary.csv', rows)
    lines = ['# 参数空间与源验证EMA的一阶反馈', '',
             '两组均为28轮固定状态；完整1592张源验证图计算检测EMA参数梯度，96张源训练图分8批同前向比较有/无原图像域loss的全局裁剪后梯度差。检测和FAB保持原权重。', '',
             '|状态|参数块|边际点积中位数|边际余弦中位数|下降方向批次/8|上升方向批次/8|',
             '|---|---|---:|---:|---:|---:|']
    for r in rows:
        cosine = f"{r['marginal_cosine_median']:.8g}" if r['marginal_cosine_median'] is not None else '无定义'
        lines.append(f"|{r['case']}|{r['block']}|{r['marginal_dot_median']:.8g}|{cosine}|{r['positive_direction_batches']}|{r['negative_direction_batches']}|")
    lines += ['', '|状态|固定源验证loss|历史28轮loss|差值|同前向梯度开关最大差值|反转GT顺序均值差|',
              '|---|---:|---:|---:|---:|---:|']
    for case in ['C08', 'C10']:
        v = read(ROOT/case/'validation_reference.json')
        lines.append(f"|{case}|{v['loss']:.9f}|{v['historical_loss']:.9f}|{v['difference']:.9g}|{v['same_forward_grad_no_grad_max_difference']:.9g}|{v['reversed_GT_mean_difference']:.9g}|")
    lines += ['', 'gV·delta正值对应同状态原Nesterov SGD和当前EMA附近的一阶下降方向；负值对应上升。delta包含原全局裁剪引起的其他梯度缩放变化，并非单独域梯度。实际步长、后续Student/EMA演化和AP不由该点积给出。', '',
              '每批Student/图像头train BN且恢复缓冲；验证EMA eval。无参数/优化器更新，原选权和正式结果保持。固定8批不是重复训练seed，源验证参与测量但其梯度不用于训练。历史验证GT随机顺序未重放，本批采用固定图像种子；同前向梯度开关、GT顺序和首批新无梯度前向的配对核对见各组validation_reference.json和validation_paired_loss_audit.csv。', '',
              '本批完成后结合跨状态源反馈判断具体机制；不预设新训练。C10正式26轮权重不改选，中心搬移分支按round31结论关闭，FAB保持。']
    (ROOT/'诊断结果.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completion.json', dict(complete=True, cases=['C08','C10'],
          source_validation_images_per_case=1592, source_training_probe_images_per_case=96,
          optimizer_updates=0, new_detection_training_jobs=0, unseen_used=False,
          report=str(ROOT/'诊断结果.md')))


if __name__ == '__main__':
    main()
