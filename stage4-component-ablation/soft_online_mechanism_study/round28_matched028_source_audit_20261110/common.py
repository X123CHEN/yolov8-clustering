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
    return {'C10_matched028': Path('/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_mechanism_study/round27_fixed_center_assignment_refresh_100ep_seed11_20261110/C10_online_background_fresh_assignment'), 'C08': Path('/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_mechanism_study/round20_background_online_100ep_seed11_20261109/C08_online_background_style')}


def metadata():
    path = PROJECT / 'stage0-latent_domain_analysis/features/metadata.csv'
    return {r['image_path']: r for r in csv.DictReader(path.open())}
