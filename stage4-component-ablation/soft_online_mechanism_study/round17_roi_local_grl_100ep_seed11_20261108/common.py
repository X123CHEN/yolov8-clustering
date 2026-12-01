"""Paths and serialization for the source-only semantic study."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MECHANISM = ROOT.parent
PROJECT = MECHANISM.parents[1]
TUNING = MECHANISM.parent / 'soft_online_tuning'
CLASSES = ['D00', 'D10', 'D20', 'D40']


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def csv_write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def experiments():
    result = {p.name.split('_')[0]: p for p in TUNING.glob('round*/T[0-9][0-9]_*') if p.is_dir()}
    result.update({p.name.split('_')[0]: p for p in MECHANISM.glob('round*/M[0-9][0-9]_*') if p.is_dir()})
    result['C01']=Path('/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_mechanism_study/semantic_conditional_study_20261106/model_validation/C01_online_class_conditional')
    result['C02']=Path('/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_mechanism_study/round07_roi_condition_control_100ep_seed11_20261107/C02_online_unconditional_roi')
    result['C05']=__import__('pathlib').Path('/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_mechanism_study/round13_roi_adversarial_warmup_100ep_seed11_20261108/C05_online_roi_grl_warm25')
    result['C07']=ROOT/'C07_online_roi_local_grl_warm25'
    return result


def metadata():
    path = PROJECT / 'stage0-latent_domain_analysis/features/metadata.csv'
    return {r['image_path']: r for r in csv.DictReader(path.open())}
