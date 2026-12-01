"""Paths and records for Online exposure validation."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGE = ROOT.parent
PROJECT = STAGE.parent
PYTHON = '/data4/czh/anaconda3/envs/yolo_dg/bin/python'
ALLOWED_GPUS = [0, 1, 4, 5]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def jsonl(path):
    path = Path(path)
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []


def csv_rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def csv_write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inventory():
    runs = {p.name.split('_')[0]: p for p in (STAGE/'soft_online_tuning').glob('round*/T[0-9][0-9]_*') if p.is_dir()}
    runs.update({p.name.split('_')[0]: p for p in (STAGE/'soft_online_mechanism_study').glob('round*/M[0-9][0-9]_*') if p.is_dir()})
    runs.update({r['experiment']: Path(r['run']) for r in csv_rows(STAGE/'soft_online_mechanism_study/类别条件阶段汇总.csv')})
    return runs
