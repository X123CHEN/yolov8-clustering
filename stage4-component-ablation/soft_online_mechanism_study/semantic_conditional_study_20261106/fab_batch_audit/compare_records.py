"""Compare saved same-forward batch-hard records under initial/online groups."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, CLASSES, read, write, csv_write
from report_semantics import table


def compare_record(record):
    targets = record['targets']
    owners = [int(row[0]) for row in targets]
    labels = [int(row[1]) for row in targets]
    domains = [[image_domains[owner] for owner in owners]
               for image_domains in [record['initial_domains'], record['online_hard']]]
    rows = []
    for layer, saved in record['scales'].items():
        indexed = []
        for side, name in enumerate(['actual_initial_pools', 'hypothetical_online_pools']):
            mapping = {}
            for item in saved[name]:
                a, p, n = [item[key] for key in ['anchor', 'positive', 'negative']]
                assert 0 <= a < len(targets) and 0 <= p < len(targets) and 0 <= n < len(targets)
                assert a != p and labels[a] == labels[p] and labels[a] != labels[n]
                if item['pool'] == 'inter_all':
                    kind = 'inter'
                    assert set(domains[side]) == {0, 1}
                else:
                    kind = 'intra'
                    domain = int(item['pool'].split('_')[1])
                    assert domains[side][a] == domains[side][p] == domains[side][n] == domain
                key = kind, a
                assert key not in mapping
                mapping[key] = item
            indexed.append(mapping)
        for kind in ['inter', 'intra']:
            for category in [-1, 0, 1, 2, 3]:
                old, new = [{key: value for key, value in mapping.items() if key[0] == kind
                             and (category == -1 or labels[key[1]] == category)} for mapping in indexed]
                common = old.keys() & new.keys()
                changed = sum((old[key]['positive'], old[key]['negative']) !=
                              (new[key]['positive'], new[key]['negative']) for key in common)
                removed, added = len(old.keys() - new.keys()), len(new.keys() - old.keys())
                relation_changes = []
                for item in old.values():
                    a, p, n = [item[key] for key in ['anchor', 'positive', 'negative']]
                    relation_changes.append([
                        (domains[0][a] == domains[0][j]) != (domains[1][a] == domains[1][j]) for j in [p, n]])
                rows.append(dict(epoch=record['epoch'], refresh_epoch=record['refresh_epoch'], layer=layer,
                    pool=kind, disease='all' if category == -1 else CLASSES[category],
                    images=len(record['image_indices']), rois=len(targets), old_triplets=len(old),
                    hypothetical_triplets=len(new), common_anchors=len(common), changed_partners=changed,
                    removed_anchors=removed, added_anchors=added,
                    old_selection_affected=changed+removed,
                    old_selection_affected_rate=(changed+removed)/len(old) if old else None,
                    positive_domain_relation_changed=sum(pair[0] for pair in relation_changes),
                    negative_domain_relation_changed=sum(pair[1] for pair in relation_changes),
                    either_domain_relation_changed=sum(any(pair) for pair in relation_changes),
                    pool_number_changed_only=sum(old[key]['pool'] != new[key]['pool'] and
                        (old[key]['positive'], old[key]['negative']) == (new[key]['positive'], new[key]['negative'])
                        for key in common)))
    return rows


def summarize_run(run, output):
    run, output = Path(run), Path(output)
    done = read(run / 'completion.json')
    assert done['epochs_completed'] == 100 and not done['smoke_test']
    records = [run / 'refresh_snapshots' / f'epoch_{epoch+1:03d}_first_batch_triplets.json'
               for epoch in range(25, 100, 10)]
    rows = []
    inputs = []
    for refresh_epoch, path in zip(range(25, 100, 10), records):
        record = read(path)
        assert record['refresh_epoch'] == refresh_epoch and record['epoch'] == refresh_epoch+1
        assert set(record['scales']) == {'feat2', 'feat3'}
        rows.extend(compare_record(record))
        inputs.append(dict(file=str(path), epoch=record['epoch'], refresh_epoch=refresh_epoch,
            image_indices=record['image_indices'], initial_domains=record['initial_domains'],
            online_hard=record['online_hard'], rois=len(record['targets'])))
    csv_write(output / 'triplet_comparison.csv', rows)
    parts = ['# FAB初始分组与在线分组的batch记录对照', '',
        '覆盖25/35/45/55/65/75/85/95轮刷新后首个实际增强batch，两个特征尺度。'
        '初始分组对应训练实际使用的FAB分组，在线分组为同一前向特征下的假设替换；训练保持原FAB。', '',
        table(['刷新轮', '层', '池', '原有效锚点', '假设有效锚点', '同锚点配对改变', '原锚点移除', '新锚点加入', '原选择受影响/%', '原triplet域关系改变'],
              [[r['refresh_epoch'], r['layer'], r['pool'], r['old_triplets'], r['hypothetical_triplets'],
                r['changed_partners'], r['removed_anchors'], r['added_anchors'],
                f"{100*r['old_selection_affected_rate']:.3f}" if r['old_selection_affected_rate'] is not None else '无有效锚点',
                r['either_domain_relation_changed']] for r in rows if r['disease'] == 'all']), '',
        '## 统计定义', '',
        '按池类型和锚点ROI对应前后选择。域内池0/1编号不作为池类型；整体编号互换而分组不变时不记作选择受影响。'
        '原选择受影响率=(共同有效锚点的正/负索引改变数+原有效锚点被移除数)/原有效锚点数。'
        '新加入锚点单独列出。域关系改变指原triplet的锚点与正/负实例之间同域关系改变，不等于挖掘索引改变。'
        '同图ROI仍按原训练实现保留，不能与排除同图的全源候选对统计混用。完整逐类数据见CSV。', '',
        '## 解释范围', '',
        '索引由训练时保存的同前向重算记录提供，不是FAB损失函数直接返回的索引。'
        '记录覆盖每次刷新后的一个batch，不代表整轮或完整训练分布。'
        '记录不含每个triplet的hinge激活状态或损失贡献，选择变化不能量化FAB损失或梯度变化，'
        '也不能证明FAB与域对抗梯度冲突或修改FAB能改善检测。K=2跨域全体池在两域均有ROI时不依赖域编号，'
        '因此其挖掘索引可以不变而域关系改变。该分析只做审计，不修改FAB。', '']
    (output / '诊断结果.md').write_text('\n'.join(parts))
    write(output / 'completion.json', dict(complete=True, source_only=True, gpu_jobs=0,
        input_run=str(run), source_records=inputs, refreshes=8, layers=['feat2', 'feat3'],
        rows=len(rows), training_changed=False, per_refresh_batches=1,
        index_kind='saved same-forward reconstruction; not direct loss-function index instrumentation'))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT/'model_validation/C01_online_class_conditional')
    parser.add_argument('--output', type=Path, default=ROOT/'fab_batch_audit/C01_complete')
    args = parser.parse_args()
    summarize_run(args.run, args.output)
