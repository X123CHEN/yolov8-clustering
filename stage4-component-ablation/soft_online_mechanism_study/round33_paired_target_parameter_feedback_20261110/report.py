"""Summarize within-state q28-minus-q25 source feedback."""
import csv
import statistics
from common import ROOT, read, write, csv_write


def main():
    paired, summary = [], []
    for case in ['C08', 'C10']:
        assert read(ROOT/case/'completion.json')['complete']
        rows = list(csv.DictReader((ROOT/case/'parameter_feedback.csv').open()))
        assert len(rows) == 48
        indexed = {(int(r['batch']), r['block'], r['version']): r for r in rows}
        for block in ['all', 'backbone', 'neck_head']:
            group = []
            for batch in range(8):
                q25, q28 = [indexed[(batch, block, version)] for version in ['q25', 'q28']]
                row = dict(case=case, block=block, batch=batch,
                           dot_q25=float(q25['marginal_dot']), dot_q28=float(q28['marginal_dot']),
                           q28_minus_q25_dot=float(q28['marginal_dot'])-float(q25['marginal_dot']))
                paired.append(row)
                group.append(row)
            summary.append(dict(case=case, block=block,
                  dot_q25_median=statistics.median(r['dot_q25'] for r in group),
                  dot_q28_median=statistics.median(r['dot_q28'] for r in group),
                  paired_dot_delta_median=statistics.median(r['q28_minus_q25_dot'] for r in group),
                  q28_better_batches=sum(r['q28_minus_q25_dot']>0 for r in group),
                  q25_better_batches=sum(r['q28_minus_q25_dot']<0 for r in group), batches=8))
    csv_write(ROOT/'paired_target_deltas.csv', paired)
    csv_write(ROOT/'summary.csv', summary)
    full = [r for r in summary if r['block'] == 'all']
    q28_clue = all(r['q28_better_batches']>=6 and r['paired_dot_delta_median']>0 for r in full)
    q25_clue = all(r['q25_better_batches']>=6 and r['paired_dot_delta_median']<0 for r in full)
    lines = ['# 同状态目标版本的参数反馈', '',
             '两组各96张源图/8批；同一Student/图像头前向比较已有q25/q28，保持原检测/FAB/域权重、GRL、train BN及全局裁剪。完整源验证EMA梯度复用round32，无新增验证遍历或全源特征提取。', '',
             '|状态|参数块|q25点积中位数|q28点积中位数|配对差中位数/q28−q25|q28较好批次|q25较好批次|',
             '|---|---|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"|{r['case']}|{r['block']}|{r['dot_q25_median']:.8g}|{r['dot_q28_median']:.8g}|{r['paired_dot_delta_median']:.8g}|{r['q28_better_batches']}/8|{r['q25_better_batches']}/8|")
    lines += ['', f'预登记的两个状态各至少6/8批且中位数同向：q28方向线索={q28_clue}，q25方向线索={q25_clue}。', '',
              '正配对差表示q28比q25对当前EMA附近源验证loss的一阶下降方向更有利。只作同一状态内的比较；各组有自己的源验证梯度，不能把跨模型点积大小差异直接归因于目标。每组实际目标对round32复现误差在actual_target_reproduction.csv。', '',
              '固定源分组不是重复seed；反事实没有模型/优化器更新，没有新检测AP，不支持直接将验证梯度用于训练或调权。未达到方向门槛时关闭此目标版本反馈分支，不扩目标轮次/频次/中心/权重网格；达到门槛也须结合既有源语义和源验证轨迹后判断尚未验证的具体机制。FAB保持。']
    (ROOT/'诊断结果.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completion.json', dict(complete=True, source_only=True,
          cases=['C08', 'C10'], q28_directional_clue=q28_clue, q25_directional_clue=q25_clue,
          new_validation_passes=0, new_full_source_feature_extractions=0,
          optimizer_updates=0, new_detection_training_jobs=0, unseen_used=False))


if __name__ == '__main__':
    main()
