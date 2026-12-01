"""Prepare the EMA feature-source intervention against completed M04."""
import csv
import json
import pprint
import shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'round01_fixed_temperature_100ep_seed11_20261104'
SUITE=ROOT/'round03_ema_full_target_100ep_seed11_20261105'
NAME='M06_ema25_r100_fixedT'
REF='M04_student25_r100_fixedT'
M02='M02_ema25_r050_fixedT'
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
    assert not SUITE.exists()
    for label in ['M02','M04']:assert json.loads((BASE/f'checks/{label}_final/verification.json').read_text())['passed']
    SUITE.mkdir()
    for name in ['configs','launch_logs','baseline','checks',NAME]:(SUITE/name).mkdir()
    shutil.copytree(BASE/'source_snapshot',SUITE/'source_snapshot',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    prev=json.loads((BASE/'configs'/f'{REF}.json').read_text())
    config={**prev,'experiment':NAME,'title':'完整目标替换下检测EMA聚类特征','gpu':1,'online_feature_model':'ema',
        'reference_experiment':REF,'change_summary':'相对M04仅聚类特征来源Student改为检测EMA；中心全量重拟合和目标完整替换不变',
        'hypothesis':'固定温度与目标完整替换下，检测EMA特征能否减弱Student轨迹中的聚类跳变'}
    write(SUITE/'configs'/f'{NAME}.json',config)
    write(SUITE/NAME/'experiment_record.json',dict(experiment=NAME,reference=str(BASE/REF),secondary_reference=str(BASE/M02),previous=prev,resolved=config,
        only_algorithm_change='online_feature_model: student -> ema',evidence=str(BASE/'checks/epoch050/前50轮诊断.md')))
    with (SUITE/'source_snapshot/component_config.py').open('a') as f:f.write('\nEXPERIMENTS['+repr(NAME)+'] = '+pprint.pformat(config,sort_dicts=False)+'\n')
    p=SUITE/'source_snapshot/new_experiments/component_ablation/workflow.py'
    p.write_text(p.read_text().replace("== 'soft_online_mechanism_fixed_temperature':","== 'soft_online_mechanism_ema_full_target':"))
    p=SUITE/'source_snapshot/mechanism_report.py';t=p.read_text().replace('# 固定实际温度匹配实验','# 完整目标替换下的EMA特征验证').replace('每组仅关闭动态温度；FAB保持原配置。','相对M04仅将Student聚类特征改为检测EMA；目标更新率1、中心全量重拟合和FAB保持原配置。')
    t=t.replace("    (suite.parent/'实验总览.md').write_text('\\n'.join(text)+'\\n')\n",'')
    # Each batch writes its own report; the root README indexes the batches.
    t='\n'.join(line for line in t.split('\n') if "suite.parent/'实验总览.md'" not in line)
    p.write_text(t)
    rows=[row for row in csv.DictReader((BASE/'comparison.csv').open()) if row['experiment'] in [REF,M02]]
    with (SUITE/'baseline/comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    manifest=json.loads((BASE/'run_manifest.json').read_text());manifest.update(suite=str(SUITE),experiment_group='soft_online_mechanism_ema_full_target',source_dependency_reference=str(BASE/'source_snapshot'),direct_references={NAME:str(BASE/REF)})
    write(SUITE/'run_manifest.json',manifest)
    write(SUITE/'status.json',dict(complete=False,jobs={NAME:dict(gpu=1,phase='queued',predecessor=None)}))
    for name in ['environment.txt','clustering_environment.txt']:shutil.copy2(BASE/name,SUITE/name)
    launch=(ROOT/'round02_center_ema_100ep_seed11_20261105/launch.py').read_text()
    launch=launch.replace('center-smoothing','EMA-feature').replace('M05_student25_r100_fixedT_center050',NAME).replace("=='7'","=='1'").replace('GPU7','GPU1').replace("CUDA_VISIBLE_DEVICES='7'","CUDA_VISIBLE_DEVICES='1'").replace('gpu=7','gpu=1')
    (SUITE/'launch.py').write_text(launch)
    print(SUITE)
if __name__=='__main__':main()
