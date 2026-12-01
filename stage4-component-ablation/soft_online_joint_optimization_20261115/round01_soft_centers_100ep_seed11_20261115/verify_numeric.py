"""Check the fitting objective and unchanged hard-fit path on actual source features."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

suite = Path(__file__).resolve().parent
manifest = json.loads((suite / 'run_manifest.json').read_text())
old = Path(manifest['source_dependency_reference'])
new = suite / 'source_snapshot/new_experiments/component_ablation/kmeans_fit.py'
spec = importlib.util.spec_from_file_location('soft_fit', new)
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
features = Path(manifest['direct_references']['J01_student_r100_soft_centers']) / 'domain_cache/current_style_features.npy'
checks = suite / 'checks'
for label, script in [('old', old/'new_experiments/component_ablation/kmeans_fit.py'), ('new', new)]:
    subprocess.run([sys.executable, str(script), '--features', str(features), '--output', str(checks/f'{label}_hard.npz')], check=True)
a = np.load(checks/'old_hard.npz'); b = np.load(checks/'new_hard.npz')
assert all(np.array_equal(a[k],b[k]) for k in a.files)
temperature = float(np.load(Path(manifest['direct_references']['J01_student_r100_soft_centers'])/'domain_cache/epoch_000.npz')['temperature'])
x = np.load(features)
centers, labels, stats = module.soft_center_fit(x, a['centers'], temperature)
assert stats['converged']
assert stats['center_distance'] > 1e-3
assert min(stats['soft_mass']) > 1 and len(np.unique(labels)) == 2
assert stats['objective'][-1] < stats['objective'][0]
assert not np.allclose(centers, a['centers'])
excluded = {'experiment','title','gpu','reference_experiment','change_summary','hypothesis','online_center_fit'}
diffs = {}
for path in sorted((suite/'configs').glob('*.json')):
    candidate = json.loads(path.read_text())
    base = json.loads((suite/'baseline'/f"{candidate['reference_experiment']}.json").read_text())
    diff = {k:[base.get(k),candidate.get(k)] for k in set(base)|set(candidate) if k not in excluded and base.get(k)!=candidate.get(k)}
    assert not diff, diff
    diffs[candidate['experiment']] = dict(only_algorithm_change='online_center_fit: hard -> soft')
result=dict(passed=True, hard_path_exact=True, real_source_rows=len(x), soft_fit=stats, configurations=diffs)
(checks/'numeric_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False))
