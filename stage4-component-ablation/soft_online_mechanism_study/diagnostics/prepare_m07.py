"""Prepare the existing center-smoothing mechanism with M01 as matched control."""
import csv,json,pprint,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'round01_fixed_temperature_100ep_seed11_20261104';CODE=ROOT/'round02_center_ema_100ep_seed11_20261105';SUITE=ROOT/'round05_center_target050_100ep_seed11_20261105';NAME='M07_student25_r050_fixedT_center050';REF='M01_student25_r050_fixedT'
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
assert not SUITE.exists();assert json.loads((BASE/'checks/final/verification.json').read_text())['passed'];SUITE.mkdir()
for n in ['configs','launch_logs','baseline','checks',NAME]:(SUITE/n).mkdir()
shutil.copytree(CODE/'source_snapshot',SUITE/'source_snapshot',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
previous=json.loads((BASE/'configs'/f'{REF}.json').read_text());config={**previous,'experiment':NAME,'title':'目标平滑条件下的中心平滑','gpu':6,'center_update_rate':.5,'reference_experiment':REF,'change_summary':'相对M01仅中心更新率从1改为0.5；软目标更新率仍为0.5','hypothesis':'在已有目标平滑条件下，中心平滑是否仍改变刷新几何与检测效果'}
write(SUITE/'configs'/f'{NAME}.json',config);write(SUITE/NAME/'experiment_record.json',dict(experiment=NAME,reference=str(BASE/REF),previous=previous,resolved=config,only_algorithm_change='center_update_rate: 1 -> 0.5',evidence=str(BASE/'checks/final/完整结论.md')))
with (SUITE/'source_snapshot/component_config.py').open('a') as f:f.write('\nEXPERIMENTS['+repr(NAME)+'] = '+pprint.pformat(config,sort_dicts=False)+'\n')
p=SUITE/'source_snapshot/mechanism_report.py';p.write_text(p.read_text().replace('相对M04仅将中心更新率设为0.5；软目标完整替换','相对M01仅将中心更新率设为0.5；软目标更新率0.5'))
row=next(x for x in csv.DictReader((BASE/'comparison.csv').open()) if x['experiment']==REF)
with (SUITE/'baseline/comparison.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
manifest=json.loads((CODE/'run_manifest.json').read_text());manifest.update(suite=str(SUITE),source_dependency_reference=str(CODE/'source_snapshot'),direct_references={NAME:str(BASE/REF)});write(SUITE/'run_manifest.json',manifest)
write(SUITE/'status.json',dict(complete=False,jobs={NAME:dict(gpu=6,phase='queued',predecessor=None)}))
for n in ['environment.txt','clustering_environment.txt']:shutil.copy2(CODE/n,SUITE/n)
launch=(CODE/'launch.py').read_text().replace('M05_student25_r100_fixedT_center050',NAME).replace("=='7'","=='6'").replace('GPU7','GPU6').replace("CUDA_VISIBLE_DEVICES='7'","CUDA_VISIBLE_DEVICES='6'").replace('gpu=7','gpu=6')
(SUITE/'launch.py').write_text(launch)
print(SUITE)
