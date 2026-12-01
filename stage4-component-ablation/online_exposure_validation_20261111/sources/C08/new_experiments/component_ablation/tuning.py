"""Experiment records and comparisons for the Soft/Online parameter study."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

from component_config import EVALUATION
from new_experiments.component_ablation.workflow import (
    PROJECT, TUNING_REFERENCE, atomic_json, read_json, read_csv, write_csv, stamp)


def document(suite):
    manifest = read_json(suite / 'run_manifest.json')
    manifest.update(primary_metric='all7_voc_map50', secondary_metric='target4_voc_map50',
                    success_threshold=0.41, baseline_suite=str(TUNING_REFERENCE))
    manifest['evaluation'].update(primary_metric='all7_voc_map50', secondary_metric='target4_voc_map50')
    atomic_json(suite / 'run_manifest.json', manifest)
    subprocess.run([sys.executable, '-m', 'pip', 'freeze'], check=True,
                   stdout=(suite / 'environment.txt').open('w'))
    subprocess.run([str(PROJECT / 'stage0-latent_domain_analysis/.venv/bin/python'), '-m', 'pip', 'freeze'],
                   check=True, stdout=(suite / 'clustering_environment.txt').open('w'))
    baseline = suite / 'baseline'
    baseline.mkdir()
    for file in ('comparison.csv', 'domain_metrics.csv', '四组实验对比报告.md'):
        shutil.copy2(TUNING_REFERENCE / file, baseline / file)
    for name in read_json(suite / 'status.json')['jobs']:
        config = read_json(suite / 'configs' / f'{name}.json')
        reference = TUNING_REFERENCE / config['reference_experiment']
        record = dict(experiment=name, reference=str(reference), hypothesis=config['hypothesis'],
            change=config['change_summary'], resolved_config=config,
            source_snapshot=str(suite / 'source_snapshot'),
            launch_script=str(suite / 'launch_logs' / f'{name}.sh'),
            baseline_run_config=read_json(reference / 'run_config.json'),
            evaluation_protocol=read_json(reference / 'testing/evaluation_config.json'))
        atomic_json(suite / name / 'experiment_record.json', record)
        (suite / name / 'README.md').write_text(
            f"# {config['title']}\n\n对照：{reference}\n\n改动：{config['change_summary']}\n\n"
            f"假设：{config['hypothesis']}\n\n"
            "完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。\n"
            "本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。\n"
            "四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。\n")
    queue_description = '\n'.join(
        f"GPU{q['gpu']}：" + ' → '.join(read_json(suite / 'configs' / f'{n}.json')['title'] for n in q['experiments'])
        for q in manifest['queues'])
    method_description = ('T04每次硬K-means刷新后设置T=0.5*median(|d0-d1|)，刷新间固定；不引入软中心、Teacher或中心EMA。'
        if manifest['experiment_group'] == 'soft_online_tuning' else
        '各组仅调整域对抗权重或软目标温度，具体对照与假设见experiment_record.json。训练与聚类算法沿用第一批源码。')
    if manifest['experiment_group'] == 'soft_online_tuning_online_schedule':
        method_description = ('本批固定对抗权重0.029158658325890714与温度系数0.5，仅调整首次在线重聚类轮次和刷新间隔；'
                              '训练与聚类算法沿用第一批源码，具体因果对照见experiment_record.json。')
    if manifest['experiment_group'] == 'soft_online_tuning_online_targets':
        method_description = ('本批以T12为直接对照，固定对抗权重、初始温度系数0.5及20/10更新日程；'
                              'T13只启用当前源训练距离自适应温度，T14只启用更新率0.25的软目标平滑。')
    if manifest['experiment_group'] == 'soft_online_tuning_feature_stability':
        method_description = ('本批以T13为直接对照，固定2倍对抗权重、动态温度与完整软目标替换；'
                              'T15仅推迟首次重聚类至25轮，T16仅使用已有检测EMA提取聚类特征。')
    if manifest['experiment_group'] == 'soft_online_tuning_temperature_pairs':
        method_description = ('本批固定2倍对抗权重；T35相对T02仅改温度系数至0.375，'
                              'T36/T37相对T19仅改温度系数至0.375/0.625。'
                              '温度同时作用于初始目标和在线刷新；Online保持Student、25/10、目标更新率0.5。'
                              '同温度Fixed对照分别T35/T09，复用0.5配对T02/T19；训练算法不变。')
    if manifest['experiment_group'] == 'soft_online_tuning_smoothed_strength':
        method_description = ('本批保留目标更新率0.5、动态温度系数0.5；T33以T19 Student 25/10为对照，'
                              'T34以T30 EMA 20/10为对照，仅降低对抗权重2倍至1.5倍。'
                              'T07为同权重Soft Fixed对照；训练、特征与聚类算法不变。')
    if manifest['experiment_group'] == 'soft_online_tuning_warm23':
        method_description = ('本批固定2倍对抗权重、动态温度系数0.5、目标更新率0.5和间隔10轮；'
                              'T31相对T19、T32相对T30仅将首次刷新改为23轮，特征分别为Student/EMA。'
                              '结合已有20/25轮结果检查局部时机与特征来源交互；训练算法及EMA参数不变。')
    if manifest['experiment_group'] == 'soft_online_tuning_ema_smoothing':
        method_description = ('本批固定2倍对抗权重、动态温度系数0.5、目标更新率0.5和间隔10轮；'
                              'T29相对T19、T30相对T28仅将Student聚类特征改为已有检测EMA，首次刷新分别25/20轮。'
                              '配对T17/T16检验EMA条件下目标平滑增量；训练算法与EMA参数不变。')
    if manifest['experiment_group'] == 'soft_online_tuning_rate_schedule':
        method_description = ('本批以T19为直接对照，保持2倍对抗权重、Student特征、动态温度系数0.5与间隔10轮；'
                              'T27仅将目标更新率0.5降至0.25，T28仅将首次刷新25轮提前至20轮。'
                              '与T02比较Online增量，与T13/T15/T19检验更新率和首次时机的交互。')
    if manifest['experiment_group'] == 'soft_online_tuning_hard_online':
        method_description = ('本批关闭Soft，保持2倍对抗权重；T23–T26分别为Student/EMA特征与20/25轮首次更新的四种组合，间隔10轮。'
                              '复用T05 Hard Fixed和T02 Soft Fixed，分别配对T13/T15/T16/T17验证组件增量。')
    if manifest['experiment_group'] == 'soft_online_tuning_target_strength':
        method_description = ('本批以T15为直接对照，保留Student特征、25/10日程和动态温度；'
                              'T19/T20只改目标更新率0.5/0.75，T21/T22只改对抗权重1.5倍/2.5倍。')
    if manifest['experiment_group'] == 'soft_online_tuning_ema_schedule':
        method_description = ('本批以T16为直接对照，保持2倍权重、检测EMA特征、动态温度及完整目标替换；'
                              'T17仅推迟首次更新到25轮，T18仅将刷新间隔缩短到5轮。训练与聚类算法沿用第七批源码。')
    (suite / 'README.md').write_text(f"""# Soft/Online 调参：{suite.name}

目标为七域等权VOC AP50至少41%，以原始数值all7_voc_map50>=0.41判断。
固定seed11、100轮、batch12、workers8、Unique、初始化、FAB分组、SGD/Adam、确定性后端与标准七域测试。
以最低源验证检测loss选检测EMA。训练与聚类仅使用源训练数据，验证与测试不拟合聚类。

{queue_description}
每个任务完成训练及七域测试后，队列才运行下一组。失败停止该卡队列，检查进程与状态后处理。
统一入口为source_snapshot/train_components.py；源码与配置在prepare时冻结，后续根目录改动不影响本批。
{method_description}

各实验experiment_record.json记录假设、相对对照的改动、完整配置、启动脚本与历史评估协议。
run_config.json记录实际训练参数；training_state.pt保存模型、EMA、优化器、随机状态与域缓存。
保留训练/测试日志、逐轮指标、域缓存、best/last权重及完整测试结果。
environment.txt与clustering_environment.txt分别记录训练和K-means环境；源码快照记录实际算法。
source_snapshot仍使用项目内既有数据与初始化权重，数据、S0缓存和基础权重需一并保留。

comparison.csv与调参对比报告.md每30秒随worker刷新，汇总到上级experiments.csv及实验总览.md。
历史对照直接复用；最终采用的新共同参数配方补匹配Hard对照，数值达标与Soft独立收益分开判断。
各批verification.json记录对应检查范围；仅标量调参时验证配置差异、训练源码与已验证快照的一致性。
本批是seed11探索性调参，七域测试被重复用于搜索反馈，不能据此宣称独立测试或跨seed稳定收益。

依据：历史Soft Fixed的第11至25轮首batch对抗/检测梯度比中位数约0.0859%，Hard Fixed约0.560%。
历史Soft Online刷新后平均最大归属概率由初始0.836升至约0.911至0.919；Hard Online源域下降但未见域略升。
这些是待检验机制的线索，不等于已证明的AP下降原因。
对抗训练依据：https://jmlr.org/papers/volume17/15-239/15-239.pdf
温度与软分配依据：https://people.inf.ethz.ch/arbenz/Rose98-IEEE-Proc.pdf
""")


def report(suite):
    state = read_json(suite / 'status.json')
    baselines = {r['experiment']: r for r in read_csv(suite / 'baseline/comparison.csv')}
    rows, domain_rows = [], []
    for name, job in state['jobs'].items():
        folder = suite / name
        config = read_json(suite / 'configs' / f'{name}.json')
        history = read_csv(folder / 'metrics/metrics_epoch.csv')
        done = read_json(folder / 'testing/completion.json')
        metrics = {r['domain']: r for r in read_csv(folder / 'testing/summary.csv')}
        complete = (job['phase'] == 'complete' and done.get('images') == 9433
                    and done.get('domains_completed') == 7 and not done.get('smoke_test'))
        row = dict(experiment=name, title=config['title'], suite=str(suite), gpu=config['gpu'],
            phase=job['phase'], epochs_completed=len(history),
            selected_epoch=read_json(folder / 'best_checkpoint.json').get('epoch'),
            reference_experiment=config['reference_experiment'], change=config['change_summary'])
        for split, domains in [('all7', EVALUATION['domains']), ('target4', EVALUATION['target_domains']),
                               ('source3', EVALUATION['source_domains'])]:
            for metric in ('voc_map50', 'coco_map50', 'coco_map50_95'):
                row[f'{split}_{metric}'] = sum(float(metrics[d][metric]) for d in domains)/len(domains) if complete else None
        for split in ('all7', 'target4', 'source3'):
            key = f'{split}_voc_map50'
            row[f'{split}_baseline_delta_pp'] = (row[key] - float(baselines[config['reference_experiment']][key]))*100 if complete else None
        eligible = config['soft_assignment'] or config['online_clustering']
        row['goal_reached'] = complete and eligible and row['all7_voc_map50'] >= .41
        timing = read_json(folder / 'timing.json')
        row.update(training_s=timing.get('training_s'), testing_s=timing.get('testing_s'))
        rows.append(row)
        for domain in EVALUATION['domains']:
            domain_rows.append(dict(experiment=name, domain=domain, **{
                k: float(metrics[domain][k]) if complete else None
                for k in ('voc_map50', 'coco_map50', 'coco_map50_95')}))
    write_csv(suite / 'comparison.csv', rows)
    write_csv(suite / 'domain_metrics.csv', domain_rows)
    def display(value, delta=False):
        return '待完成' if value is None else (f'{value:+.4f}' if delta else f'{value*100:.4f}')
    def metric_display(row, key, delta=False):
        return '未测试' if row['phase'] == 'trained_no_test' else display(row[key], delta)
    lines = ['# Soft/Online 调参对比', '', '七域等权VOC AP50目标≥41%；选权仍采用最低源验证检测loss。', '',
             '| 实验 | 改动 | 状态 | 轮数 | best轮次 | 七域VOC/% | 对原方案/pp | 未见四域VOC/% | 源三域VOC/% |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['experiment']} | {row['change']} | {row['phase']} | {row['epochs_completed']} | {row['selected_epoch'] or '—'} | {metric_display(row, 'all7_voc_map50')} | {metric_display(row, 'all7_baseline_delta_pp', True)} | {metric_display(row, 'target4_voc_map50')} | {metric_display(row, 'source3_voc_map50')} |")
    lines += ['', '对照为baseline目录中的同一统一入口历史结果；共同参数调整需匹配Hard对照后解释组件收益。',
              'Hard Fixed仅作为对照，不计入Soft/Online达标方案。本批为单seed探索性优化。目标达标与跨seed稳定性分开判断。', '']
    (suite / '调参对比报告.md').write_text('\n'.join(lines))
    all_rows = []
    for path in sorted(suite.parent.glob('*/comparison.csv')):
        all_rows.extend(read_csv(path))
    write_csv(suite.parent / 'experiments.csv', all_rows)
    def eligible_result(row):
        config = read_json(Path(row['suite']) / 'configs' / f"{row['experiment']}.json")
        return config.get('soft_assignment') or config.get('online_clustering')
    completed = [r for r in all_rows if r.get('all7_voc_map50') and eligible_result(r)]
    best = max(completed, key=lambda r: float(r['all7_voc_map50'])) if completed else None
    atomic_json(suite.parent / 'tracking.json', dict(updated_at=stamp(), goal=.41, best=best,
        batches=[str(p.parent) for p in sorted(suite.parent.glob('*/run_manifest.json'))],
        goal_reached=bool(best and float(best['all7_voc_map50']) >= .41)))
    overview = ['# Soft/Online 调参总览', '',
        '目标：至少一个保留组件核心思想的方案七域等权VOC AP50≥41%；T01–T10使用GPU4/5，T11–T18使用GPU2/3，T19–T32使用GPU0/1/2/3，T33/T34使用GPU6/7。', '',
        'T01–T10中，T02 Soft Fixed（对抗权重0.029158658325890714、温度系数0.5）的七域VOC最高为40.9583%，同参数启用原Online的T10降至39.6944%。',
        'T23–T26已完成：Hard Online最高T25为40.5926%，较同权重T05提高0.4071个百分点，但对应Soft/Online七域交互均为负；Online最高仍为T19的40.8567%。',
        'T29/T30七域40.5779%/40.7546%，均未超过T19；EMA与更新率0.5在20轮首次刷新时有正向七域交互，在25轮为负。第十三批GPU0 T31、GPU1 T32保持更新率0.5，分别检验Student/EMA的23轮首次刷新；完整100轮后自动七域测试，50轮及完成通知。', '',
        'T31/T32七域40.6587%/40.7303%，23轮未超过各自已有最佳首次时机。T33/T34七域40.5129%/40.7125%，降低权重未超过T19/T30；T34较同权重T07提高0.1065个百分点。', '',
        '第十五批GPU0 T35补温度0.375的Soft Fixed，GPU1 T36、GPU6 T37分别检验Student 25/10、更新率0.5下温度0.375/0.625，复用T09作为0.625 Fixed对照。继续原调参阶段，检验温度×Online；完整100轮及标准七域评估，50轮和完成通知。详见[后续实验安排](后续实验安排.md)。新机制阶段尚未启动，届时另存同级soft_online_mechanism_study目录。', '',
        '| 批次/实验 | 状态 | 完成轮数 | 七域VOC/% | 修改 |', '|---|---|---:|---:|---|']
    for row in all_rows:
        value = float(row['all7_voc_map50'])*100 if row['all7_voc_map50'] else None
        result = ('未测试' if row['phase'] == 'trained_no_test' else '待完成') if value is None else f'{value:.4f}'
        overview.append(f"| {row['suite'].rsplit('/', 1)[-1]}/{row['experiment']} | {row['phase']} | {row['epochs_completed']} | {result} | {row['change']} |")
    overview += ['', '完整数值见experiments.csv，各批次保存独立源码、配置、启动命令和实验记录。', '']
    (suite.parent / '实验总览.md').write_text('\n'.join(overview))
