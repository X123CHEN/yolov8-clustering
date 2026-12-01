"""Prepare, launch, and summarize the four controlled component experiments."""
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


PROJECT = Path('/data4/czh/yolov8-cluster/yolov8-hard-clustering')
HISTORY = PROJECT / 'stage3-soft-online/soft_online_100ep_seed11_20261016_175055'
AUDIT = PROJECT / 'docs/methods/audits/20261018_latent_unique_kway_soft_fixed'
STAGE2 = PROJECT / 'stage2-k-way/kway_comparison_100ep_seed11_20261015'
JOBS = {
    '00_detector_only': (0, '纯检测', False, False),
    '01_latent_multi_unique': (1, '潜在域多专家', True, True),
    '02_latent_kway_hard': (4, '潜在域Hard K-way', True, True),
    '03_latent_kway_soft_fixed': (5, '潜在域Soft Fixed K-way', True, True),
}
DOMAINS = ('Japan', 'India', 'United_States', 'Norway', 'new_Czech', 'new_China_Drone', 'new_China_MotorBike')
PROTOCOL_KEYS = ('confidence_mode', 'confidence', 'nms_iou', 'score_threshold', 'input_shape',
                 'letterbox', 'tta', 'classes', 'coordinates', 'test_list_sha256', 'decoder_sha256')


def stamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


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
    state = read_json(suite / 'status.json')
    rows, details = [], []
    for name, (gpu, title, adversarial, fab) in JOBS.items():
        folder = suite / name
        epochs = read_csv(folder / 'metrics/metrics_epoch.csv')
        done = read_json(folder / 'testing/completion.json')
        complete = done.get('images') == 9433 and done.get('domains_completed') == 7 and not done.get('smoke_test')
        metrics = {row['domain']: row for row in read_csv(folder / 'testing/summary.csv')}
        timing = read_json(folder / 'timing.json')
        row = dict(experiment=name, title=title, gpu=gpu, phase=state['jobs'][name]['phase'],
                   seed=11, epochs_completed=len(epochs), adversarial=adversarial, triplet=fab,
                   selected_epoch=read_json(folder / 'best_checkpoint.json').get('epoch'),
                   best_val_loss=read_json(folder / 'best_checkpoint.json').get('val_loss'),
                   training_s=timing.get('training_s'), testing_s=timing.get('testing_s'),
                   train_batch_s=sum(float(r['train_time_s']) for r in epochs),
                   student_steps=sum(int(r['steps']) for r in epochs))
        for metric in ('voc_map50', 'coco_map50', 'coco_map50_95'):
            for split, selected in (('all', DOMAINS), ('source', DOMAINS[:3]), ('target', DOMAINS[3:])):
                row[f'{split}_{metric}'] = sum(float(metrics[d][metric]) for d in selected) / len(selected) if complete else None
        rows.append(row)
        for domain in DOMAINS:
            details.append(dict(experiment=name, domain=domain, **{
                metric: float(metrics[domain][metric]) if complete else None
                for metric in ('voc_map50', 'coco_map50', 'coco_map50_95', 'precision_macro', 'recall_macro', 'f1_macro')}))
    write_csv(suite / 'comparison.csv', rows)
    write_csv(suite / 'domain_metrics.csv', details)
    differences = []
    for left, right, meaning in [(1, 0, '加入多专家对抗与FAB的联合变化'),
                                  (2, 1, '整个域对抗模块替换'), (3, 2, '固定中心Hard至Soft'),
                                  (2, 0, 'Hard K-way与FAB相对纯检测'),
                                  (3, 0, 'Soft K-way与FAB相对纯检测')]:
        a, b = rows[left], rows[right]
        difference = dict(left=a['experiment'], right=b['experiment'], meaning=meaning)
        for field in ('all_voc_map50', 'source_voc_map50', 'target_voc_map50',
                      'all_coco_map50', 'all_coco_map50_95', 'target_coco_map50_95'):
            difference[field + '_pp'] = (a[field] - b[field]) * 100 if a[field] is not None and b[field] is not None else None
        differences.append(difference)
    write_csv(suite / 'paired_differences.csv', differences)
    def number(value, multiplier=100):
        return '待完成' if value is None else f'{value * multiplier:.4f}'
    lines = ['# 四组组件对照实验', '',
             '四组统一seed11、100轮、Unique、batch12、640输入、基础预训练初始化、检测EMA和最低源验证检测loss选权重。', '',
             '统一开启全局确定性算法、关闭cuDNN benchmark、固定cuBLAS工作区。测试沿用标准七域9433张图片及原VOC/COCO口径。', '',
             '| 实验 | GPU | 状态 | 轮数 | 七域VOC/% | 源三域VOC/% | 未见四域VOC/% | 七域COCO AP50:95/% |',
             '|---|---:|---|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f'| {row["title"]} | {row["gpu"]} | {row["phase"]} | {row["epochs_completed"]} | '
                     f'{number(row["all_voc_map50"])} | {number(row["source_voc_map50"])} | '
                     f'{number(row["target_voc_map50"])} | {number(row["all_coco_map50_95"])} |')
    lines += ['', '| 比较 | 含义 | 七域VOC/pp | 未见四域VOC/pp |', '|---|---|---:|---:|']
    for d in differences:
        lines.append(f'| {d["left"]} − {d["right"]} | {d["meaning"]} | '
                     f'{number(d["all_voc_map50_pp"], 1)} | {number(d["target_voc_map50_pp"], 1)} |')
    lines += ['', '## 历史结果参照', '',
              '历史批次采用不同后端，单独展示；组件差分使用本批结果。', '',
              '| 历史实验 | 七域VOC/% | 源三域VOC/% | 未见四域VOC/% |', '|---|---:|---:|---:|']
    for row in read_csv(suite / 'historical/results.csv'):
        lines.append(f'| {row["experiment"]} | {float(row["avg7_voc_map50_percent"]):.4f} | '
                     f'{float(row["source3_voc_map50_percent"]):.4f} | {float(row["target4_voc_map50_percent"]):.4f} |')
    lines += ['', '## 解释范围', '',
              '多专家相对纯检测同时加入对抗与FAB，不能分离两者独立贡献；Hard至Soft保持固定聚类中心及FAB分组。', '',
              '本批为一个配对seed，耗时为实际运行成本；稳定收益和速度结论需要配对重复及受控计时。', '']
    temporary = suite / '四组实验对比报告.md.tmp'
    temporary.write_text('\n'.join(lines))
    temporary.replace(suite / '四组实验对比报告.md')


def prepare(suite):
    suite.mkdir(parents=True, exist_ok=False)
    for name in ('configs', 'launch_logs', 'checks', 'historical'):
        (suite / name).mkdir()
    snapshot = suite / 'source_snapshot'
    shutil.copytree(HISTORY / 'source_snapshot', snapshot, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(PROJECT / 'new_experiments/component_ablation', snapshot / 'new_experiments/component_ablation',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (snapshot / 'run_components.py').write_text(
        'from pathlib import Path\nfrom new_experiments.stage3_soft_online.bootstrap import main\n'
        'main(Path(__file__).resolve().parent)\n')
    shutil.copy2(PROJECT / 'tools/run_deterministic_parity.py', snapshot / 'run_reference_deterministic.py')
    shutil.copy2(AUDIT / 'results.csv', suite / 'historical/results.csv')
    shutil.copy2(AUDIT / 'domain_results.csv', suite / 'historical/domain_results.csv')
    atomic_json(suite / 'historical/sources.json', dict(
        audit_report=str(PROJECT / 'docs/methods/07_三组实验公平性与阶段验收.md'),
        original_records=str(AUDIT / 'evidence.json'),
        stage1=str(PROJECT / 'stage1-latent-domain/comparison_20261005_100ep'),
        stage2=str(STAGE2), stage3=str(HISTORY)))
    jobs = {}
    suffix = suite.name.rsplit('seed11_', 1)[-1]
    for name, (gpu, title, adversarial, fab) in JOBS.items():
        (suite / name).mkdir()
        screen = f'components_{name[:2]}_gpu{gpu}_{suffix}'
        config = dict(experiment=name, gpu=gpu, title=title, seed=11, epochs=100,
                      batch_size=12, num_workers=8, adversarial=adversarial, triplet=fab,
                      alpha_domain=0.014579329162945357, center_update='fixed',
                      deterministic_algorithms=True, cudnn_benchmark=False,
                      cublas_workspace_config=':4096:8')
        atomic_json(suite / 'configs' / f'{name}.json', config)
        jobs[name] = dict(gpu=gpu, title=title, screen=screen, phase='prepared')
        command = [sys.executable, '-u', str(snapshot / 'run_components.py'),
                   'new_experiments.component_ablation.workflow', 'worker', '--suite', str(suite), '--experiment', name]
        (suite / 'launch_logs' / f'{name}.sh').write_text(
            '#!/bin/bash\nset -euo pipefail\n' + f'cd {shlex.quote(str(PROJECT))}\n' +
            f'export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu}\n' +
            'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8\n' +
            f'exec {shlex.join(command)} >> {shlex.quote(str(suite / name / "worker.log"))} 2>&1\n')
    import torch
    import torchvision
    atomic_json(suite / 'run_manifest.json', dict(project=str(PROJECT), suite=str(suite), created_at=stamp(),
                python=sys.executable, environment=dict(python=platform.python_version(), torch=torch.__version__,
                torchvision=torchvision.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version()),
                epochs=100, seed=11, training_images=12742, validation_images=1592, test_images=9433,
                initialization=str(PROJECT / 'model_data/yolov8_s.pth'), jobs=jobs,
                source_snapshot_origin=str(HISTORY / 'source_snapshot'),
                checkpoint_selection='minimum image-weighted source-validation detection loss; detector EMA',
                historical_evaluation=read_json(STAGE2 / '04_latent_kway_unique/testing/evaluation_config.json')))
    atomic_json(suite / 'status.json', dict(complete=False, jobs=jobs))
    (suite / 'README.md').write_text('''# 统一协议四组组件实验

| GPU | 实验目录 | 训练目标 |
|---:|---|---|
| 0 | `00_detector_only` | 仅检测，无专家、判别器、GRL及Triplet |
| 1 | `01_latent_multi_unique` | 检测＋0.7×双专家LSGAN对抗＋0.3×FAB |
| 4 | `02_latent_kway_hard` | 检测＋单K=2判别器Hard CE/GRL＋0.3×FAB |
| 5 | `03_latent_kway_soft_fixed` | 检测＋单K=2判别器Soft CE/GRL＋0.3×FAB |

## 共同协议

四组均从 `model_data/yolov8_s.pth` 独立初始化。seed11、100轮、总batch12、workers8、640输入、FP32、Unique源训练12,742张、完整源验证1,592张，每轮1,062步。基线使用与其他组完全相同的图像列表和增强，不采用历史Repeat基线。源域标签只在辅助分支启用时影响损失。

检测器、检测损失、对象特征提取、Triplet挖掘、SGD/Adam及100轮LR日程采用历史源码。关闭Mosaic/MixUp/FFT/MixStyle，保留原单图增强。Student梯度裁剪范数2.0。所有组保留相同的检测EMA；源验证检测loss最低者选为best。

K-way域权重固定0.014579329162945357，GRL采用原全步数调度；不重新标定或使用目标域调参。Soft固定Stage0特征、scaler、K=2中心及温度111.03002952565828，从第1轮使用；没有Online、Teacher或中心EMA。三组FAB始终使用相同固定硬域分组。纯检测基线不调用FAB，也不创建专家、域判别器或其优化器。

四组共同开启 `torch.use_deterministic_algorithms(True)`，关闭cuDNN benchmark，使用确定性cuDNN，设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。确定性后端与历史正式运行不同，历史终值作为参照单列。

## 测试与结果

各组100轮完成后自动测试其best检测EMA，标准七域共9,433张：类别置信度0.001、按类别NMS IoU0.5、P/R/F1分数门限0.5、resize640、无letterbox、无TTA。主表七域等权VOC AP50，另列源三域、未见四域及COCO AP50/AP50:95。

`四组实验对比报告.md`、`comparison.csv`、`domain_metrics.csv`、`paired_differences.csv` 随worker进度更新。`historical/`汇总此前L/M2/K/A/B五组结果，来源见sources.json；历史差异不混入本批组件差分。

纯检测→多专家比较同时加入对抗与FAB；多专家→Hard K-way替换整个对抗模块；Hard→Soft只改变固定域监督目标。当前为一个配对seed，用于同批复核，稳定结论仍需重复实验。

## 查看、恢复与归档

`status.json`给出screen及GPU映射。每个实验保存training.log、testing.log、worker.log、metrics/metrics_epoch.csv、epoch_audit.jsonl、best_checkpoint.json和完整training_state.pt。`source_snapshot/`为本批实际执行代码，`checks/`只保存启动前验证。

查看screen：`screen -ls`。重新执行对应 `launch_logs/<实验名>.sh` 可从完整training_state.pt恢复本组；启动前确认本组已有进程已退出。手工刷新报告：

```bash
/data4/czh/anaconda3/envs/yolo_dg/bin/python source_snapshot/run_components.py new_experiments.component_ablation.workflow report --suite .
```
''')
    summarize(suite)
    print(suite, flush=True)


def launch(suite):
    if not read_json(suite / 'verification.json').get('passed'):
        raise RuntimeError('Execution and historical parity checks must pass before launch')
    state = read_json(suite / 'status.json')
    for name, job in state['jobs'].items():
        if job['phase'] != 'prepared':
            raise RuntimeError(f'{name} is not prepared')
    for name, job in state['jobs'].items():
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
    entry = suite / 'source_snapshot/run_components.py'
    timing = read_json(folder / 'timing.json')
    def update(phase, **extra):
        with (suite / 'report.lock').open('a') as shared:
            fcntl.flock(shared, fcntl.LOCK_EX)
            state = read_json(suite / 'status.json')
            state['jobs'][name].update(phase=phase, worker_pid=os.getpid(), updated_at=stamp(), **extra)
            state['complete'] = all(j['phase'] == 'complete' for j in state['jobs'].values())
            atomic_json(suite / 'status.json', state)
            summarize(suite)
    def run(phase, command):
        update(phase)
        started = time.perf_counter()
        with (folder / f'{phase}.log').open('ab', buffering=0) as log:
            log.write((f'START {stamp()} {command!r}\n').encode())
            process = subprocess.Popen(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
            atomic_json(folder / 'process.json', dict(phase=phase, child_pid=process.pid, worker_pid=os.getpid(), gpu=config['gpu']))
            while True:
                try:
                    code = process.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    update(phase)
        timing[phase + '_s'] = timing.get(phase + '_s', 0.) + time.perf_counter() - started
        atomic_json(folder / 'timing.json', timing)
        if code:
            raise subprocess.CalledProcessError(code, command)
    try:
        if not (folder / 'completion.json').exists():
            command = [sys.executable, '-u', str(entry), 'new_experiments.component_ablation.training',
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
        reference = read_json(suite / 'run_manifest.json')['historical_evaluation']
        actual = read_json(evaluation / 'evaluation_config.json')
        for key in PROTOCOL_KEYS:
            if actual[key] != reference[key]:
                raise ValueError('Evaluation protocol differs: ' + key)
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
    parser.add_argument('--experiment', choices=JOBS)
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
