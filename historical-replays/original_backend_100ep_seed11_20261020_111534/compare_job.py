"""Compare full replay artifacts without modifying either training run."""
import json
from pathlib import Path
import numpy as np
import torch
import sys
import fcntl
from run_job import METRICS, read_csv, read_json
from run_archived import normalize
SUITE = Path(sys.argv[1]).resolve()
MANIFEST = read_json(SUITE / 'manifest.json')
RUN = SUITE / MANIFEST['experiment']
REFERENCE = Path(MANIFEST['reference_run'])
REFERENCE_EVALUATION = Path(MANIFEST['reference_evaluation'])


def compare(a, b):
    stats = dict(tensors=0, differing_tensors=0, max_tensor_abs=0.0, differing_values=0, examples=[])

    def mismatch(path):
        stats['differing_values'] += 1
        if len(stats['examples']) < 25:
            stats['examples'].append(path)

    def visit(x, y, path):
        if isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor):
            stats['tensors'] += 1
            equal = x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)
            if not equal:
                stats['differing_tensors'] += 1
                mismatch(path)
                if x.shape == y.shape and x.numel():
                    delta = float((x.double() - y.double()).abs().max())
                    stats['max_tensor_abs'] = max(stats['max_tensor_abs'], delta)
        elif isinstance(x, np.ndarray) and isinstance(y, np.ndarray):
            if x.dtype != y.dtype or not np.array_equal(x, y):
                mismatch(path)
        elif isinstance(x, dict) and isinstance(y, dict):
            for key in x.keys() | y.keys():
                if key not in x or key not in y:
                    mismatch(f'{path}/{key}')
                else:
                    visit(x[key], y[key], f'{path}/{key}')
        elif isinstance(x, (tuple, list)) and isinstance(y, (tuple, list)):
            if len(x) != len(y):
                mismatch(path + '/length')
            for index, (xx, yy) in enumerate(zip(x, y)):
                visit(xx, yy, f'{path}/{index}')
        elif x != y:
            mismatch(path)

    visit(a, b, '')
    stats['equal'] = stats['differing_values'] == 0
    return stats


def main():
    reference_rows = read_csv(REFERENCE / 'metrics/metrics_epoch.csv')
    replay_rows = read_csv(RUN / 'metrics/metrics_epoch.csv')
    assert len(reference_rows) == len(replay_rows) == 100
    fields = ('epoch',) + METRICS
    numerical_rows = lambda rows: [{key: float(row[key]) for key in fields} for row in rows]
    result = dict(reference=str(REFERENCE), replay=str(RUN),
        run_config=compare(normalize(read_json(REFERENCE / 'run_config.json')), normalize(read_json(RUN / 'run_config.json'))),
        epoch_metrics=compare(numerical_rows(reference_rows), numerical_rows(replay_rows)),
        best_checkpoint=compare(read_json(REFERENCE / 'best_checkpoint.json'), read_json(RUN / 'best_checkpoint.json')))
    for filename in ('gradient_checks.jsonl', 'epoch_audit.jsonl'):
        if not (REFERENCE / filename).exists() or not (RUN / filename).exists():
            continue
        def records(root):
            rows = [json.loads(line) for line in (root / filename).read_text().splitlines()]
            return [{k: v for k, v in row.items() if k != 'peak_mem_GB'} for row in rows]
        result[filename] = compare(records(REFERENCE), records(RUN))
    for filename in ('best_epoch_weights.pth', 'last_epoch_weights.pth', 'training_state.pt'):
        old = torch.load(REFERENCE / filename, map_location='cpu')
        new = torch.load(RUN / filename, map_location='cpu')
        result[filename] = compare(normalize(old), normalize(new))
        del old, new
    old_config = read_json(REFERENCE_EVALUATION / 'evaluation_config.json')
    new_config = read_json(RUN / 'testing/evaluation_config.json')
    excluded = {'weights', 'weights_sha256', 'decoder_path'}
    result['evaluation_protocol'] = compare(
        {k: v for k, v in old_config.items() if k not in excluded},
        {k: v for k, v in new_config.items() if k not in excluded})
    old_metrics = read_csv(REFERENCE_EVALUATION / 'summary.csv')
    new_metrics = read_csv(RUN / 'testing/summary.csv')
    result['test_metrics'] = compare(old_metrics, new_metrics)
    old_by_domain = {row['domain']: row for row in old_metrics}
    new_by_domain = {row['domain']: row for row in new_metrics}
    domains = ['Japan', 'India', 'United_States', 'Norway', 'new_Czech', 'new_China_Drone', 'new_China_MotorBike']
    means = {}
    for name, selected in [('七域', domains), ('源三域', domains[:3]), ('未见四域', domains[3:])]:
        old = sum(float(old_by_domain[d]['voc_map50']) for d in selected) / len(selected) * 100
        new = sum(float(new_by_domain[d]['voc_map50']) for d in selected) / len(selected) * 100
        means[name] = dict(reference_percent=old, replay_percent=new, difference_pp=new-old)
    result['voc_means'] = means
    result['restoration_limitations'] = MANIFEST['restoration_limitations']
    result['backend'] = read_json(SUITE / 'runtime_verification.json')['backend']
    result['all_compared_values_equal'] = all(value['equal'] for value in result.values()
                                            if isinstance(value, dict) and 'equal' in value)
    (SUITE / 'replay_comparison.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    lines = ['# 原入口与历史后端重跑对比', '',
        f"比较项目全部一致：{result['all_compared_values_equal']}。", '',
        '| 检查项 | 一致 | 差异项数 |', '|---|---|---:|']
    for key, value in result.items():
        if isinstance(value, dict) and 'equal' in value:
            lines.append(f"| {key} | {value['equal']} | {value['differing_values']} |")
    lines += ['', '| VOC AP50 | 原实验/% | 重放/% | 差值/pp |', '|---|---:|---:|---:|']
    for key, value in means.items():
        lines.append(f"| {key} | {value['reference_percent']:.6f} | {value['replay_percent']:.6f} | {value['difference_pp']:+.6f} |")
    lines += ['', '逐轮比较损失、验证AP、步数和审计记录；参数比较覆盖best、最终EMA以及最终完整训练状态。',
        '原实验没有保留每轮模型参数，因此不能判定所有中间步骤的参数逐位一致。时间与显存统计不作为数值一致性指标。', '']
    lines += ['恢复条件的已知限制：'] + MANIFEST['restoration_limitations'] + ['', '历史production后端不保证逐位重复；本报告记录差异，不把存在差异直接解释为算法错误。', '']
    (SUITE / '重跑对比报告.md').write_text('\n'.join(lines))
    with (SUITE.parent / 'report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summary = ['# 原入口与历史后端三组重跑', '',
            '| 实验 | GPU | 历史七域VOC/% | 重跑七域VOC/% | 差值/pp | 历史未见四域VOC/% | 重跑未见四域VOC/% | 差值/pp |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for folder in sorted(SUITE.parent.iterdir()):
            if not folder.is_dir():
                continue
            manifest = read_json(folder / 'manifest.json')
            result_file = folder / 'replay_comparison.json'
            if result_file.exists():
                values = read_json(result_file)['voc_means']
                a, b = values['七域'], values['未见四域']
                summary.append(f"| {manifest['job']} | {manifest['gpu']} | {a['reference_percent']:.6f} | {a['replay_percent']:.6f} | {a['difference_pp']:+.6f} | {b['reference_percent']:.6f} | {b['replay_percent']:.6f} | {b['difference_pp']:+.6f} |")
            else:
                summary.append(f"| {manifest['job']} | {manifest['gpu']} | 待汇总 | 待完成 | — | 待汇总 | 待完成 | — |")
        summary += ['', '各组与自身历史标准测试比较，不将不同阶段的终值差当作受控组件差分。',
                    'S1缺失依赖由S2快照补齐；S1/S3历史软件版本未完整记录。详细恢复来源见各组manifest.json与source_origins.json。', '']
        (SUITE.parent / '历史重跑对比报告.md').write_text('\n'.join(summary))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
