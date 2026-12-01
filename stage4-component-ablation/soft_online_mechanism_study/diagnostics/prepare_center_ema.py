"""Prepare M05, a single center-update intervention relative to completed M04."""
import csv
import json
from pathlib import Path
import pprint
import shutil

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'round01_fixed_temperature_100ep_seed11_20261104'
SUITE=ROOT/'round02_center_ema_100ep_seed11_20261105'
NAME='M05_student25_r100_fixedT_center050'
REF='M04_student25_r100_fixedT'


def write(path,x):
    path.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


def replace(path,old,new):
    text=path.read_text();assert text.count(old)==1,(path,old)
    path.write_text(text.replace(old,new))


def main():
    assert not SUITE.exists()
    assert json.loads((BASE/'checks/M04_final/verification.json').read_text())['passed']
    SUITE.mkdir()
    for name in ['configs','launch_logs','baseline','checks',NAME]: (SUITE/name).mkdir()
    shutil.copytree(BASE/'source_snapshot',SUITE/'source_snapshot',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    previous=json.loads((BASE/'configs'/f'{REF}.json').read_text())
    config={**previous,'experiment':NAME,'title':'M04配方中心更新率0.5','center_update_rate':.5,'gpu':7,
        'reference_experiment':REF,'change_summary':'仅中心更新改为对齐后0.5旧中心+0.5新K-means中心；目标更新率仍为1',
        'hypothesis':'中心平滑能否缓解固定温度、完整目标替换下的刷新结构跳变，同时保持检测效果'}
    write(SUITE/'configs'/f'{NAME}.json',config)
    write(SUITE/NAME/'experiment_record.json',dict(experiment=NAME,reference=str(BASE/REF),previous=previous,
        resolved=config,only_algorithm_change='center_update_rate: 1.0 -> 0.5',
        evidence=str(BASE/'checks/epoch050/前50轮诊断.md')))
    cfg=SUITE/'source_snapshot/component_config.py'
    with cfg.open('a') as f:
        f.write('\nEXPERIMENTS['+repr(NAME)+'] = '+pprint.pformat(config,sort_dicts=False)+'\n')
    latent=SUITE/'source_snapshot/new_experiments/component_ablation/latent_domain.py'
    replace(latent,"temperature_mode='fixed', target_update_rate=1.0):","temperature_mode='fixed', target_update_rate=1.0, center_update_rate=1.0):")
    replace(latent,'        self.target_update_rate = target_update_rate\n',
        '        self.target_update_rate = target_update_rate\n        if not 0 < center_update_rate <= 1:\n            raise ValueError("Center update rate must lie in (0, 1]")\n        self.center_update_rate = center_update_rate\n')
    replace(latent,'        self.hard = np.array([owners[path] for path in paths], dtype=np.int64)\n',
        '        self.proposed_centers = self.centers.copy()\n        self.hard = np.array([owners[path] for path in paths], dtype=np.int64)\n')
    replace(latent,'                    target_update_rate=self.target_update_rate,\n                    last_refresh_epoch=',
        '                    target_update_rate=self.target_update_rate,\n                    center_update_rate=self.center_update_rate, proposed_centers=self.proposed_centers,\n                    last_refresh_epoch=')
    replace(latent,'                            target_update_rate=self.target_update_rate)\n',
        '                            target_update_rate=self.target_update_rate,\n                            center_update_rate=self.center_update_rate, proposed_centers=self.proposed_centers)\n')
    replace(latent,'            distance = distances(features, centers)\n',
        '            self.proposed_centers = centers.copy()\n            proposed_movement = np.linalg.norm(centers-self.centers, axis=1)\n            if self.center_update_rate != 1.0:\n                centers = ((1-self.center_update_rate)*self.centers + self.center_update_rate*centers)\n            distance = distances(features, centers)\n')
    replace(latent,'                           centers=centers.tolist(), cluster_sizes=np.bincount(hard, minlength=2).tolist(),\n',
        '                           centers=centers.tolist(), cluster_sizes=np.bincount(hard, minlength=2).tolist(),\n                           center_update_rate=self.center_update_rate, proposed_centers=self.proposed_centers.tolist(),\n                           proposed_center_movement=proposed_movement.tolist(),\n')
    training=SUITE/'source_snapshot/new_experiments/component_ablation/training.py'
    replace(training,"        target_update_rate=components['online_target_update_rate']) if indexed else None",
        "        target_update_rate=components['online_target_update_rate'],\n        center_update_rate=components.get('center_update_rate', 1.0)) if indexed else None")
    replace(training,"                  online_target_update_rate=components['online_target_update_rate'],\n",
        "                  online_target_update_rate=components['online_target_update_rate'],\n                  center_update_rate=components.get('center_update_rate', 1.0),\n")
    replace(training,"'warmup_epochs', 'refresh_interval', 'online_target_update_rate', 'online_feature_model', 'smoke_steps'):",
        "'warmup_epochs', 'refresh_interval', 'online_target_update_rate', 'center_update_rate', 'online_feature_model', 'smoke_steps'):")
    workflow=SUITE/'source_snapshot/new_experiments/component_ablation/workflow.py'
    replace(workflow,"== 'soft_online_mechanism_fixed_temperature':","== 'soft_online_mechanism_center_ema':")
    report=SUITE/'source_snapshot/mechanism_report.py'
    replace(report,'# 固定实际温度匹配实验','# 聚类中心平滑匹配实验')
    replace(report,'每组仅关闭动态温度；FAB保持原配置。','相对M04仅将中心更新率设为0.5；软目标完整替换、温度和FAB保持原配置。')
    replace(report,"    (suite.parent/'实验总览.md').write_text('\\n'.join(text)+'\\n')\n",'')
    row=next(r for r in csv.DictReader((BASE/'comparison.csv').open()) if r['experiment']==REF)
    with (SUITE/'baseline/comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
    manifest=json.loads((BASE/'run_manifest.json').read_text())
    manifest.update(suite=str(SUITE),experiment_group='soft_online_mechanism_center_ema',source_dependency_reference=str(BASE/'source_snapshot'),direct_references={NAME:str(BASE/REF)})
    write(SUITE/'run_manifest.json',manifest)
    write(SUITE/'status.json',dict(complete=False,jobs={NAME:dict(gpu=7,phase='queued',predecessor=None)}))
    for name in ['environment.txt','clustering_environment.txt']:shutil.copy2(BASE/name,SUITE/name)
    print(SUITE)


if __name__=='__main__':main()
