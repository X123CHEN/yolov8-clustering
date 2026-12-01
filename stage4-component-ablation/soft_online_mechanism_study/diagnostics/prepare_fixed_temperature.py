"""Prepare four matched interventions on refresh-time temperature recalibration."""
import csv
import importlib.util
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parents[1]
TUNING=ROOT.parent/'soft_online_tuning'
SUITE=ROOT/'round01_fixed_temperature_100ep_seed11_20261104'


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    assert not SUITE.exists()
    source=next(TUNING.glob('round15_*'))/'source_snapshot'
    SUITE.mkdir()
    for sub in ['configs','launch_logs','baseline','checks']: (SUITE/sub).mkdir()
    shutil.copytree(source,SUITE/'source_snapshot',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    module_path=SUITE/'source_snapshot/component_config.py'
    spec=importlib.util.spec_from_file_location('frozen_config',module_path)
    config_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(config_module)
    jobs,records,baselines={},[],[]
    configurations={}
    for name,ref,gpu in [('M01_student25_r050_fixedT','T19',0),('M02_ema25_r050_fixedT','T29',1),
                         ('M03_ema20_r050_fixedT','T30',6),('M04_student25_r100_fixedT','T15',7)]:
        reference,=TUNING.glob(f'round*/{ref}_*')
        previous=json.loads((reference.parent/'configs'/f'{reference.name}.json').read_text())
        cfg={**previous,'experiment':name,'temperature_mode':'fixed','gpu':gpu,'title':f'{ref}配方固定实际温度',
             'reference_experiment':reference.name,'change_summary':'仅temperature_mode: source_margin -> fixed；实际温度固定初始T0',
             'hypothesis':'隔离刷新时温度重标定对软目标、对抗梯度及检测结果的作用'}
        metadata={'experiment','title','gpu','reference_experiment','change_summary','hypothesis'}
        changed={k for k in set(previous)|set(cfg) if previous.get(k)!=cfg.get(k) and k not in metadata}
        assert changed=={'temperature_mode'}
        assert previous['temperature_mode']=='source_margin' and cfg['epochs']==100 and cfg['seed']==11
        assert cfg['fab'] and cfg['fab_weight']==.3 and cfg['temperature_multiplier']==.5
        # Training and target-update implementations must match the archived direct reference.
        for relative in ['new_experiments/component_ablation/training.py','new_experiments/component_ablation/latent_domain.py']:
            assert (source/relative).read_bytes()==(reference.parent/'source_snapshot'/relative).read_bytes(),(ref,relative)
        configurations[name]=cfg
        (SUITE/name).mkdir()
        write(SUITE/'configs'/f'{name}.json',cfg)
        record=dict(experiment=name,reference=str(reference),only_algorithm_change='temperature_mode',
                    previous=previous,resolved=cfg,source_snapshot=str(SUITE/'source_snapshot'))
        write(SUITE/name/'experiment_record.json',record)
        records.append(record)
        row=next(r for r in csv.DictReader((reference.parent/'comparison.csv').open()) if r['experiment']==reference.name)
        baselines.append(row)
        jobs[name]=dict(gpu=gpu,phase='queued',predecessor=None)
    with module_path.open('a') as f:
        f.write('\n# Matched source-margin versus fixed-actual-temperature interventions.\n')
        f.write('EXPERIMENTS.update('+repr(configurations)+')\n')
        f.write("EXPERIMENT_GROUPS['soft_online_mechanism_fixed_temperature'] = "+repr(list(configurations))+'\n')
        f.write("RUN_QUEUES['soft_online_mechanism_fixed_temperature'] = "+repr([[x] for x in configurations])+'\n')
    workflow=SUITE/'source_snapshot/new_experiments/component_ablation/workflow.py'
    text=workflow.read_text()
    text=text.replace('def summarize(suite):\n',"def summarize(suite):\n    if read_json(suite / 'run_manifest.json').get('experiment_group') == 'soft_online_mechanism_fixed_temperature':\n        from mechanism_report import report\n        return report(suite)\n",1)
    workflow.write_text(text)
    shutil.copy2(ROOT/'diagnostics/mechanism_report.py',SUITE/'source_snapshot/mechanism_report.py')
    with (SUITE/'baseline/comparison.csv').open('w') as f:
        fields=list(dict.fromkeys(k for r in baselines for k in r))
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(baselines)
    original=json.loads((source.parent/'run_manifest.json').read_text())
    write(SUITE/'run_manifest.json',dict(project=str(PROJECT),suite=str(SUITE),
        experiment_group='soft_online_mechanism_fixed_temperature',python='/data4/czh/anaconda3/envs/yolo_dg/bin/python',
        primary_metric='all7_voc_map50',secondary_metric='target4_voc_map50',success_threshold=.41,
        evaluation=original['evaluation'],historical_evaluation=original['historical_evaluation'],
        source_dependency_reference=str(source),direct_references={r['experiment']:r['reference'] for r in records}))
    write(SUITE/'status.json',dict(complete=False,jobs=jobs))
    write(SUITE/'verification.json',dict(passed=True,checks=[
        'Only temperature_mode differs from each direct reference, excluding display and placement metadata.',
        'Training loop and latent target implementation match all four archived direct references byte-for-byte.',
        'Fixed temperature branch is the existing implementation; initial targets, rate, schedule, source features and FAB retained.',
        '100 epochs, seed11, source-validation selection and standard seven-domain evaluation retained.'],
        config_pairs=records))
    for name in ['environment.txt','clustering_environment.txt']:
        shutil.copy2(source.parent/name,SUITE/name)
    shutil.copy2(ROOT/'实验计划.md',SUITE/'README.md')
    print(SUITE)


if __name__=='__main__':main()
