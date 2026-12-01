"""Prepare, launch, and report the two isolated original-D experiments."""
import argparse
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from utils.comparison_training import atomic_json
from new_experiments.stage3_original_d_ema.latent_domain import EXPERIMENTS

PROJECT = Path('/data4/czh/yolov8-cluster/yolov8-hard-clustering')
HISTORY = PROJECT / 'stage3-soft-online/soft_online_100ep_seed11_20261016_175055'
STAGE2 = PROJECT / 'stage2-k-way/kway_comparison_100ep_seed11_20261015/04_latent_kway_unique'
DOMAINS = ('Japan', 'India', 'United_States', 'Norway', 'new_Czech', 'new_China_Drone', 'new_China_MotorBike')
PROTOCOL_KEYS = ('confidence_mode', 'confidence', 'nms_iou', 'score_threshold', 'input_shape',
                 'letterbox', 'tta', 'classes', 'coordinates', 'test_list_sha256', 'decoder_sha256')


def stamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def read_csv(path):
    if not path.exists():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(suite):
    status = read_json(suite / 'status.json')
    rows, details = [], []
    for name in EXPERIMENTS:
        folder = suite / name
        epochs = read_csv(folder / 'metrics/metrics_epoch.csv')
        completion = read_json(folder / 'testing/completion.json')
        complete = completion.get('images') == 9433 and completion.get('domains_completed') == 7 and not completion.get('smoke_test')
        metrics = {r['domain']: r for r in read_csv(folder / 'testing/summary.csv')}
        timing = read_json(folder / 'timing.json')
        refresh_file = folder / 'domain_cache/refresh_metrics.jsonl'
        refresh = [json.loads(line) for line in refresh_file.read_text().splitlines()] if refresh_file.exists() else []
        row = dict(experiment=name, gpu=status['jobs'][name]['gpu'], phase=status['jobs'][name]['phase'],
                   seed=11, epochs_completed=len(epochs),
                   selected_epoch=read_json(folder / 'best_checkpoint.json').get('epoch'),
                   training_s=timing.get('training_s'), testing_s=timing.get('testing_s'),
                   online_refresh_s=sum(r['refresh_time_s'] for r in refresh), refresh_count=len(refresh),
                   latest_temperature=refresh[-1]['temperature'] if refresh else None)
        for metric in ('voc_map50', 'coco_map50', 'coco_map50_95'):
            for split, domains in (('all', DOMAINS), ('target', DOMAINS[3:]), ('source', DOMAINS[:3])):
                row[f'{split}_{metric}'] = sum(float(metrics[d][metric]) for d in domains) / len(domains) if complete else None
        rows.append(row)
        for domain in DOMAINS:
            details.append(dict(experiment=name, domain=domain, **{
                metric: float(metrics[domain][metric]) if complete else None
                for metric in ('voc_map50', 'coco_map50', 'coco_map50_95', 'precision_macro', 'recall_macro', 'f1_macro')}))
    write_csv(suite / 'comparison.csv', rows)
    write_csv(suite / 'domain_metrics.csv', details)
    def number(value, multiplier=100):
        return '待完成' if value is None else f'{value * multiplier:.4f}'
    lines = ['# 原版 D 与中心 EMA＋EMA Teacher 对比', '',
             '两组均从 model_data/yolov8_s.pth 初始化，seed11、Unique、100轮、batch12、640输入。', '',
             '固定历史 scaler 与 FAB Triplet 分组；warmup 10轮后每5轮执行一次全量软M步，温度为当前源训练距离差的中位数。', '',
             'E 使用当前 Student；F 使用参数EMA系数0.999的浅层Teacher，并对每次软中心提议应用系数0.5的中心EMA。', '',
             '两组使用相同的确定性后端。检测EMA及最低源验证检测loss选权重的规则沿用历史设置。', '',
             '测试沿用第一阶段标准复测及Stage-2 100轮协议：类别置信度0.001、NMS IoU 0.5、P/R/F1阈值0.5、直接resize640、无TTA。', '',
             '| 实验 | GPU | 状态 | 已记录轮数 | Avg.7 VOC/% | Unseen Avg.4 VOC/% | Avg.7 COCO/% |',
             '|---|---:|---|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f'| {row["experiment"]} | {row["gpu"]} | {row["phase"]} | {row["epochs_completed"]} | {number(row["all_voc_map50"])} | {number(row["target_voc_map50"])} | {number(row["all_coco_map50"])} |')
    differences = dict(comparison='F minus E: joint center and teacher EMA', left=rows[1]['experiment'], right=rows[0]['experiment'])
    for key in ('all_voc_map50', 'target_voc_map50', 'all_coco_map50', 'target_coco_map50', 'target_coco_map50_95'):
        a, b = rows[1][key], rows[0][key]
        differences[key + '_pp'] = (a - b) * 100 if a is not None and b is not None else None
    write_csv(suite / 'paired_differences.csv', [differences])
    lines += ['', f'F−E：Avg.7 VOC {number(differences["all_voc_map50_pp"], 1)} pp；未见四域VOC {number(differences["target_voc_map50_pp"], 1)} pp。', '',
              '该差分评价中心EMA与Teacher EMA的联合增量，不能分别归因于单个组件。', '',
              '本套件为一个配对seed；历史四组仅作参照，本批温度和软中心更新规则与历史实际D不同。', '']
    temporary = suite / '两组实验对比报告.md.tmp'
    temporary.write_text('\n'.join(lines))
    temporary.replace(suite / '两组实验对比报告.md')


def prepare(suite):
    suite.mkdir(parents=True, exist_ok=False)
    for name in ('configs', 'launch_logs', 'checks'):
        (suite / name).mkdir()
    snapshot = suite / 'source_snapshot'
    shutil.copytree(HISTORY / 'source_snapshot', snapshot, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(PROJECT / 'new_experiments/stage3_original_d_ema', snapshot / 'new_experiments/stage3_original_d_ema',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    entry = snapshot / 'run_original_d.py'
    entry.write_text("from pathlib import Path\nfrom new_experiments.stage3_soft_online.bootstrap import main\nmain(Path(__file__).resolve().parent)\n")
    jobs = {}
    for gpu, name in enumerate(EXPERIMENTS):
        (suite / name).mkdir()
        session = f's3orig_{"E" if gpu == 0 else "F"}_gpu{gpu}_{suite.name.rsplit("seed11_", 1)[1]}'
        jobs[name] = dict(gpu=gpu, phase='prepared', screen=session)
        atomic_json(suite / 'configs' / f'{name}.json', dict(experiment=name, gpu=gpu, seed=11, epochs=100,
                    batch_size=12, num_workers=8, alpha_domain=0.014579329162945357,
                    warmup_epochs=10, refresh_interval=5, soft_m_steps_per_refresh=1,
                    temperature_multiplier=1., center_ema_decay=.5 if gpu else 0.,
                    teacher_ema_decay=.999 if gpu else None))
        command = [sys.executable, '-u', str(entry), 'new_experiments.stage3_original_d_ema.workflow',
                   'worker', '--suite', str(suite), '--experiment', name]
        (suite / 'launch_logs' / f'{name}.sh').write_text('#!/bin/bash\nset -euo pipefail\n' +
            f'cd {shlex.quote(str(PROJECT))}\n' +
            f'export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu}\n' +
            'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8\n' +
            f'exec {shlex.join(command)} >> {shlex.quote(str(suite / name / "worker.log"))} 2>&1\n')
    atomic_json(suite / 'run_manifest.json', dict(project=str(PROJECT), suite=str(suite), created_at=stamp(),
                historical_stage3=str(HISTORY), historical_stage2=str(STAGE2),
                initialization=str(PROJECT / 'model_data/yolov8_s.pth'), epochs=100, seed=11,
                training_images=12742, validation_images=1592, test_images=9433,
                python=sys.executable, deterministic_backend=True, jobs=jobs,
                historical_evaluation=read_json(STAGE2 / 'testing/evaluation_config.json')))
    atomic_json(suite / 'status.json', dict(complete=False, jobs=jobs))
    (suite / 'README.md').write_text('''# 原版 D 与双 EMA 实验

两组从 `model_data/yolov8_s.pth` 初始化，seed11、100轮、batch12、Unique源训练12,742张、源验证1,592张。检测损失、FAB Triplet、单K-way判别器、GRL和优化器沿用历史配置。

- E_original_D：当前Student提取风格特征，周期性执行全量软中心更新，动态温度。
- F_original_D_center_teacher_EMA：相同流程，风格特征来自Teacher，并对软中心提议做中心EMA。

## 聚类规则

初始中心、256维风格缓存、固定scaler沿用历史源域产物。初始软目标的温度为距离差中位数，系数1.0。前10轮固定初始目标；完成10、15、…、95轮后刷新。

每次刷新：使用当前编码器无增强提取全部源训练特征；在旧中心下计算距离、温度中位数和软归属；执行一次全量软加权M步；F再按 `c = 0.5*c_old + 0.5*c_proposed` 平滑；按与上轮硬分配的最大重合对齐编号；基于最终中心重新计算距离、温度和软目标。一次刷新只有一个M步，不额外迭代至收敛。

Teacher仅复制Student的stem/dark2/dark3，初始参数相同；每个Student优化步后按 `theta_T = 0.999*theta_T + 0.001*theta_S` 更新浮点参数及BN浮点buffer，整数计数复制Student。Teacher始终eval、无梯度，仅提取聚类特征；其状态及更新步数随训练checkpoint保存。

现有检测模型EMA继续独立更新，并按最低源验证检测loss选择检测EMA权重。FAB Triplet分组保持历史固定标签，软目标及中心不参与反向传播。

## 连续性与结果解释

本批两组统一开启确定性算法、关闭cuDNN benchmark、使用确定性cuDNN及固定cuBLAS配置。历史正式实验未采用同一确定性后端，耗时不作为直接算法速度对照。

训练完成后自动用既有评估器运行7域共9,433张图片：类别置信度0.001、NMS IoU 0.5、P/R/F1阈值0.5、resize640、无letterbox、无TTA。主表保留Avg.7 VOC，同时单独报告未见四域与COCO指标。目标域数据不参与聚类和超参数/权重选择。

本批F−E仅衡量中心EMA与Teacher EMA的联合增量。两组均是原版软中心/动态温度方法，不是历史四组中的实际D；一个seed不支持统计显著性结论。

进度见 `status.json`、各实验 `training.log` 和 `metrics/metrics_epoch.csv`；结束后自动更新 `两组实验对比报告.md`、`comparison.csv`、`domain_metrics.csv`、`paired_differences.csv`。
''')
    summarize(suite)
    print(suite, flush=True)


def launch(suite):
    if not read_json(suite / 'verification.json').get('passed'):
        raise RuntimeError('Preflight verification must pass before launch')
    state = read_json(suite / 'status.json')
    for name, job in state['jobs'].items():
        if job['phase'] != 'prepared':
            raise RuntimeError(f'{name} has already been launched')
        subprocess.run(['screen', '-dmS', job['screen'], 'bash', str(suite / 'launch_logs' / f'{name}.sh')], check=True)
        print('SCREEN_STARTED', job['screen'], flush=True)
    atomic_json(suite / 'launch_manifest.json', dict(launched_at=stamp(), jobs=state['jobs']))


def worker(suite, name):
    folder = suite / name
    lock = (folder / 'worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not read_json(suite / 'verification.json').get('passed'):
        raise RuntimeError('Preflight verification has not passed')
    config = read_json(suite / 'configs' / f'{name}.json')
    entry = suite / 'source_snapshot/run_original_d.py'
    timing = read_json(folder / 'timing.json')
    def update(phase, **extra):
        with (suite / 'report.lock').open('a') as shared:
            fcntl.flock(shared, fcntl.LOCK_EX)
            state = read_json(suite / 'status.json')
            state['jobs'][name].update(phase=phase, worker_pid=os.getpid(), updated_at=stamp(), **extra)
            state['complete'] = all(j['phase'] == 'complete' for j in state['jobs'].values())
            atomic_json(suite / 'status.json', state)
            summarize(suite)
        print(stamp(), name, phase, extra, flush=True)
    def run(phase, command):
        update(phase)
        started = time.perf_counter()
        with (folder / f'{phase}.log').open('ab', buffering=0) as log:
            process = subprocess.Popen(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
            atomic_json(folder / 'process.json', dict(phase=phase, child_pid=process.pid, worker_pid=os.getpid(), gpu=config['gpu']))
            code = process.wait()
        timing[phase + '_s'] = timing.get(phase + '_s', 0.) + time.perf_counter() - started
        atomic_json(folder / 'timing.json', timing)
        if code:
            raise subprocess.CalledProcessError(code, command)
    try:
        if not (folder / 'completion.json').exists():
            command = [sys.executable, '-u', str(entry), 'new_experiments.stage3_original_d_ema.training',
                       '--experiment', name, '--results_path', str(suite), '--epochs', '100', '--seed', '11',
                       '--batch_size', '12', '--num_workers', '8', '--alpha_domain', str(config['alpha_domain'])]
            if (folder / 'training_state.pt').exists():
                command.append('--resume')
            run('training', command)
        done = read_json(folder / 'completion.json')
        if done.get('smoke_test') or done.get('epochs_completed') != 100:
            raise RuntimeError('Formal training has not completed 100 epochs')
        selected = read_json(folder / 'best_checkpoint.json')['epoch']
        update('training_complete', selected_epoch=selected)
        evaluation = folder / 'testing'
        if not (evaluation / 'completion.json').exists():
            run('testing', [sys.executable, '-u', str(entry), 'new_experiments.kway_domain.evaluation',
                           '--weights', str(folder / 'best_epoch_weights.pth'), '--output', str(evaluation),
                           '--experiment', name, '--seed', '11'])
        actual = read_json(evaluation / 'evaluation_config.json')
        historical = read_json(STAGE2 / 'testing/evaluation_config.json')
        for key in PROTOCOL_KEYS:
            if actual[key] != historical[key]:
                raise ValueError('Historical evaluation differs: ' + key)
        done = read_json(evaluation / 'completion.json')
        if done.get('smoke_test') or done.get('images') != 9433 or done.get('domains_completed') != 7:
            raise RuntimeError('Seven-domain evaluation is incomplete')
        update('complete', selected_epoch=selected)
    except BaseException as error:
        update('failed', error=repr(error))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'launch', 'worker', 'report'))
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--experiment', choices=EXPERIMENTS)
    args = parser.parse_args()
    suite = args.suite.resolve()
    if args.action == 'worker':
        if args.experiment is None:
            parser.error('worker requires --experiment')
        worker(suite, args.experiment)
    else:
        {'prepare': prepare, 'launch': launch, 'report': summarize}[args.action](suite)


if __name__ == '__main__':
    main()
