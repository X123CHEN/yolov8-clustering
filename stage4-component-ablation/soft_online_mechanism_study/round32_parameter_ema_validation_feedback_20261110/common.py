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

