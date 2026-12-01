"""Freeze, verify, launch and report the four shared hard-domain experiments."""
import argparse
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from component_config import EVALUATION, EXPERIMENTS, resolve

PROJECT = Path('/data4/czh/yolov8-cluster/yolov8-hard-clustering')
REFERENCE = PROJECT / 'stage4-component-ablation/controlled_100ep_seed11_20261018_171850'
PROTOCOL_KEYS = ('confidence_mode', 'confidence', 'nms_iou', 'score_threshold', 'input_shape',
                 'letterbox', 'tta', 'classes', 'coordinates', 'test_list_sha256', 'decoder_sha256')


def stamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def read_csv(path):
    if not path.exists():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.with_suffix('.tmp').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix('.tmp').replace(path)


def summarize(suite):
    state = read_json(suite / 'status.json')
    rows, domains = [], []
    for name, job in state['jobs'].items():
        folder = suite / name
        config = read_json(suite / 'configs' / f'{name}.json')
        epochs = read_csv(folder / 'metrics/metrics_epoch.csv')
        done = read_json(folder / 'testing/completion.json')
        complete = done.get('images') == 9433 and done.get('domains_completed') == 7 and not done.get('smoke_test')
        metrics = {row['domain']: row for row in read_csv(folder / 'testing/summary.csv')}
        row = dict(experiment=name, title=config['title'], gpu=config['gpu'], phase=job['phase'],
            epochs_completed=len(epochs), selected_epoch=read_json(folder / 'best_checkpoint.json').get('epoch'))
        for split, selected in [('target4', EVALUATION['target_domains']),
                                ('all7', EVALUATION['domains']), ('source3', EVALUATION['source_domains'])]:
            for metric in ('voc_map50', 'coco_map50', 'coco_map50_95'):
                row[f'{split}_{metric}'] = sum(float(metrics[d][metric]) for d in selected) / len(selected) if complete else None
        row.update(read_json(folder / 'timing.json'))
        rows.append(row)
        for domain in EVALUATION['domains']:
            domains.append(dict(experiment=name, domain=domain, **{
                key: float(metrics[domain][key]) if complete else None
                for key in ('voc_map50', 'coco_map50', 'coco_map50_95', 'precision_macro', 'recall_macro', 'f1_macro')}))
    # All rows use the same columns while workers are at different stages.
    timing_keys = ('training_s', 'testing_s')
    for row in rows:
        for key in timing_keys:
            row.setdefault(key, None)
    write_csv(suite / 'comparison.csv', rows)
    write_csv(suite / 'domain_metrics.csv', domains)
    differences = []
    for a, b, meaning in [(1, 0, '国家域多专家对抗与FAB相对纯检测'),
                          (2, 1, '国家域至潜在域：域划分、专家数量及FAB分组联合变化'),
                          (3, 2, '潜在域整个对抗模块由多专家替换为Hard K-way'),
                          (3, 0, '潜在域Hard K-way与FAB相对纯检测')]:
        left, right = rows[a], rows[b]
        row = dict(left=left['experiment'], right=right['experiment'], meaning=meaning)
        for key in ('target4_voc_map50', 'all7_voc_map50', 'target4_coco_map50_95'):
            row[key + '_pp'] = (left[key] - right[key]) * 100 if left[key] is not None and right[key] is not None else None
        differences.append(row)
    write_csv(suite / 'paired_differences.csv', differences)
    def number(value):
        return '待完成' if value is None else f'{value * 100:.4f}'
    lines = ['# 四组统一入口实验', '',
        '主要指标为未见四域等权VOC AP50，七域等权VOC AP50共同报告；标准测试9433张。',
        '四组使用相同Unique图像与增强、seed11、100轮、batch12、workers8和确定性后端；以最低源验证检测loss选取检测EMA。', '',
        '| 实验 | GPU | 状态 | 轮数 | 未见四域VOC/% | 七域VOC/% | 源三域VOC/% | 未见四域COCO AP50:95/% |',
        '|---|---:|---|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['title']} | {row['gpu']} | {row['phase']} | {row['epochs_completed']} | {number(row['target4_voc_map50'])} | {number(row['all7_voc_map50'])} | {number(row['source3_voc_map50'])} | {number(row['target4_coco_map50_95'])} |")
    lines += ['', '| 比较 | 解释 | 未见四域差值/pp | 七域差值/pp |', '|---|---|---:|---:|']
    for row in differences:
        target, all7 = row['target4_voc_map50_pp'], row['all7_voc_map50_pp']
        lines.append(f"| {row['left']} − {row['right']} | {row['meaning']} | {'待完成' if target is None else f'{target:+.4f}'} | {'待完成' if all7 is None else f'{all7:+.4f}'} |")
    lines += ['', '本批为一个配对seed；不能据此宣称跨种子稳定优势。纯检测对照不能分离对抗和FAB的独立贡献。',
        '训练过程源验证AP沿用S4日志口径，不作为测试主指标或选权依据；最终七域评估显式使用标准类别置信度解码器。', '']
    temp = suite / '四组实验对比报告.md.tmp'
    temp.write_text('\n'.join(lines))
    temp.replace(suite / '四组实验对比报告.md')


def prepare(suite):
    suite.mkdir(parents=True, exist_ok=False)
    for name in ('configs', 'launch_logs', 'checks'):
        (suite / name).mkdir()
    snapshot = suite / 'source_snapshot'
    frozen = REFERENCE / 'source_snapshot'
    snapshot.mkdir()
    for name in ('nets', 'utils', 'new_experiments'):
        shutil.copytree(frozen / name, snapshot / name,
            ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'stage3_soft_online', 'component_ablation'))
    shutil.copy2(frozen / 'yolo.py', snapshot / 'yolo.py')
    for name in ('component_config.py', 'train_components.py'):
        shutil.copy2(PROJECT / name, snapshot / name)
    shutil.copytree(PROJECT / 'new_experiments/component_ablation', snapshot / 'new_experiments/component_ablation',
        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    jobs = {}
    suffix = suite.name.rsplit('seed11_', 1)[-1]
    for name in EXPERIMENTS:
        config = resolve(name)
        (suite / name).mkdir()
        atomic_json(suite / 'configs' / f'{name}.json', config)
        screen = f"unified_{name[:2]}_gpu{config['gpu']}_{suffix}"
        jobs[name] = dict(gpu=config['gpu'], screen=screen, phase='prepared')
        command = [sys.executable, '-u', '-m', 'new_experiments.component_ablation.workflow',
                   'worker', '--suite', str(suite), '--experiment', name]
        shell = '#!/bin/bash\nset -euo pipefail\n' + f'cd {shlex.quote(str(snapshot))}\n'
        shell += f"export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={config['gpu']}\n"
        shell += 'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1\n'
        shell += f'exec {shlex.join(command)} >> {shlex.quote(str(suite / name / "worker.log"))} 2>&1\n'
        (suite / 'launch_logs' / f'{name}.sh').write_text(shell)
    import torch
    import torchvision
    atomic_json(suite / 'run_manifest.json', dict(project=str(PROJECT), suite=str(suite), created_at=stamp(),
        python=sys.executable, environment=dict(python=platform.python_version(), torch=torch.__version__,
        torchvision=torchvision.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version()),
        primary_metric=EVALUATION['primary_metric'], secondary_metric=EVALUATION['secondary_metric'],
        evaluation=EVALUATION, source_dependency_reference=str(frozen),
        historical_evaluation=read_json(REFERENCE / '03_latent_kway_soft_fixed/testing/evaluation_config.json')))
    atomic_json(suite / 'status.json', dict(complete=False, jobs=jobs))
    (suite / 'README.md').write_text('''# 统一入口四组硬域实验

训练入口为source_snapshot/train_components.py；唯一组件配置为source_snapshot/component_config.py。
GPU0纯检测、GPU1国家域多专家、GPU2潜在域多专家、GPU3潜在域Hard K-way，各用独立screen。
所有组Unique12742张，完整源验证1592张，100轮、seed11、总batch12、workers8、FP32、640输入。
采用S4确定性后端、检测EMA、最低源验证检测loss选权，以及相同SGD/Adam和100轮余弦学习率。
保留S4 worker播种及增强规则；本批不混入播种修复。无Soft、在线更新、Teacher或中心EMA。

未见四域等权VOC AP50为主要判断指标，同时报告七域、源三域、逐域VOC及COCO指标。
完成训练后自动测试best检测EMA，标准七域9433张，confidence0.001、NMS0.5、无letterbox、无TTA。
训练过程源验证AP仅沿用S4日志口径，最终测试显式使用存档标准解码器。

国家域与潜在域多专家比较改变域划分、专家数量及FAB分组；多专家至K-way替换整个对抗模块。
纯检测至DG方案共同增加对抗与FAB，不支持独立FAB贡献结论。本批为单个配对seed。

status.json每30秒更新；各组training.log/testing.log记录运行。
四组实验对比报告.md、comparison.csv、domain_metrics.csv及paired_differences.csv自动更新。
verification.json记录短程数值一致性、组件开关和标准解码器检查；launch_verification.json记录正式首批核验。
''')
    summarize(suite)
    print(suite, flush=True)


def worker(suite, name):
    if not read_json(suite / 'verification.json').get('passed'):
        raise RuntimeError('Verification must pass before formal training')
    config = read_json(suite / 'configs' / f'{name}.json')
    folder = suite / name
    lock = (folder / 'worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    snapshot = suite / 'source_snapshot'
    timing = {}
    def update(phase, **extra):
        with (suite / 'report.lock').open('a') as shared:
            fcntl.flock(shared, fcntl.LOCK_EX)
            state = read_json(suite / 'status.json')
            state['jobs'][name].update(phase=phase, worker_pid=os.getpid(), updated_at=stamp(),
                epochs_completed=len(read_csv(folder / 'metrics/metrics_epoch.csv')), **extra)
            state['complete'] = all(job['phase'] == 'complete' for job in state['jobs'].values())
            atomic_json(suite / 'status.json', state)
            summarize(suite)
    def run(phase, command):
        started = time.monotonic()
        with (folder / f'{phase}.log').open('xb', buffering=0) as stream:
            stream.write((repr(command) + '\n').encode())
            process = subprocess.Popen(command, cwd=snapshot, stdout=stream, stderr=subprocess.STDOUT)
            while True:
                update(phase, child_pid=process.pid)
                try:
                    code = process.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    pass
        timing[phase + '_s'] = time.monotonic() - started
        atomic_json(folder / 'timing.json', timing)
        if code:
            raise subprocess.CalledProcessError(code, command)
    try:
        run('training', [sys.executable, '-u', str(snapshot / 'train_components.py'),
            '--experiment', name, '--results_path', str(suite)])
        done = read_json(folder / 'completion.json')
        if done.get('epochs_completed') != config['epochs'] or done.get('smoke_test'):
            raise RuntimeError('Formal training is incomplete')
        run('testing', [sys.executable, '-u', '-m', 'new_experiments.component_ablation.evaluate',
            '--weights', str(folder / 'best_epoch_weights.pth'), '--output', str(folder / 'testing'),
            '--experiment', name, '--seed', str(config['seed'])])
        actual = read_json(folder / 'testing/evaluation_config.json')
        historical = read_json(suite / 'run_manifest.json')['historical_evaluation']
        if any(actual[key] != historical[key] for key in PROTOCOL_KEYS):
            raise RuntimeError('Evaluation protocol differs from the S4 standard protocol')
        done = read_json(folder / 'testing/completion.json')
        if done.get('images') != 9433 or done.get('domains_completed') != 7 or done.get('smoke_test'):
            raise RuntimeError('Seven-domain evaluation is incomplete')
        update('complete', selected_epoch=read_json(folder / 'best_checkpoint.json')['epoch'])
    except BaseException as error:
        update('failed', error=repr(error))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'verify', 'launch', 'worker', 'report'))
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--experiment', choices=EXPERIMENTS)
    args = parser.parse_args()
    suite = args.suite.resolve()
    if args.action == 'prepare':
        prepare(suite)
    elif args.action == 'verify':
        from new_experiments.component_ablation.verify import verify
        verify(suite)
    elif args.action == 'launch':
        if not read_json(suite / 'verification.json').get('passed'):
            raise RuntimeError('Verification must pass before launch')
        for name, job in read_json(suite / 'status.json')['jobs'].items():
            subprocess.run(['screen', '-dmS', job['screen'], 'bash', str(suite / 'launch_logs' / f'{name}.sh')], check=True)
            print('SCREEN_STARTED', job['screen'], flush=True)
    elif args.action == 'worker':
        if args.experiment is None:
            parser.error('--experiment is required for worker')
        worker(suite, args.experiment)
    else:
        summarize(suite)


if __name__ == '__main__':
    main()
