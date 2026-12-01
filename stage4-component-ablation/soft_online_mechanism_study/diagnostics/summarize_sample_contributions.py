"""Summarize existing final-student domain probes without model execution."""
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def main():
    folders = json.loads((ROOT / 'experiment_paths.json').read_text())
    summaries = []
    for tag in ['T02', 'T19', 'T29', 'T30']:
        probe = ROOT / 'results/gradient_probes' / tag
        rows = list(csv.DictReader((probe / 'sample_contributions.csv').open()))
        folder = Path(folders[tag])
        paths = json.loads((folder / 'domain_cache/image_index.json').read_text())
        index = {path: i for i, path in enumerate(paths)}
        caches = sorted((folder / 'domain_cache').glob('epoch_*.npz'))
        with np.load(caches[-1]) as cache:
            soft = cache['soft'].copy()
            hard = cache['hard'].copy()
            nearest = cache['distances'].min(1)
        ids = np.array([index[row['image']] for row in rows])
        q = np.array([[float(row['q0']), float(row['q1'])] for row in rows])
        assert np.allclose(q, soft[ids], atol=1e-7)
        assert np.array_equal([int(row['hard']) for row in rows], hard[ids])
        ce = np.array([float(row['domain_ce']) for row in rows])
        p0 = np.array([float(row['predicted0']) for row in rows])
        h = -(soft * np.log(np.maximum(soft, 1e-30))).sum(1)
        # This residual is a logit derivative, not a backbone gradient norm.
        residual = np.sqrt(2.) * np.abs(p0 - q[:, 0])
        high_entropy = h[ids] >= np.quantile(h, .75)
        far = nearest[ids] >= np.quantile(nearest, .95)
        groups = [('hard_cluster_0', hard[ids] == 0),
                  ('hard_cluster_1', hard[ids] == 1),
                  ('entropy_top_quartile', high_entropy),
                  ('entropy_lower_three_quartiles', ~high_entropy),
                  ('distance_farthest_5pct', far),
                  ('distance_nearer_95pct', ~far)]
        for name, mask in groups:
            if not mask.any():
                continue
            summaries.append(dict(
                experiment=tag, checkpoint_epoch=100,
                target_cache=caches[-1].name, group=name,
                samples=int(mask.sum()), sample_fraction=float(mask.mean()),
                mean_domain_ce=float(ce[mask].mean()),
                domain_ce_fraction=float(ce[mask].sum() / ce.sum()),
                mean_target_entropy=float(h[ids][mask].mean()),
                mean_target0=float(q[mask, 0].mean()),
                mean_prediction0=float(p0[mask].mean()),
                mean_logit_residual_norm=float(residual[mask].mean())))
    out = ROOT / 'results/gradient_probes/contribution_summary.csv'
    with out.open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(out)
    for row in summaries:
        if row['group'].startswith('hard_cluster'):
            print(row['experiment'], row['group'],
                  'sample_share=%.4f' % row['sample_fraction'],
                  'ce_share=%.4f' % row['domain_ce_fraction'])


if __name__ == '__main__':
    main()
