"""Read archived runs and export the evidence for the three-method comparison."""
import ast
import csv
import difflib
import json
from pathlib import Path
import re

import numpy as np


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
S1 = ROOT / 'stage1-latent-domain/comparison_20261005_100ep'
T1 = ROOT / 'stage1-latent-domain/test_comparison_standard_conf_20261006_201514'
S2 = ROOT / 'stage2-k-way/kway_comparison_100ep_seed11_20261015'
S3 = ROOT / 'stage3-soft-online/soft_online_100ep_seed11_20261016_175055'
RUNS = {
    'L': (S1 / 'latent_unique', T1 / 'latent_unique'),
    'M2': (S2 / '02_latent_multi_unique', S2 / '02_latent_multi_unique/testing'),
    'K': (S2 / '04_latent_kway_unique', S2 / '04_latent_kway_unique/testing'),
    'A': (S3 / 'A_hard_fixed', S3 / 'A_hard_fixed/testing'),
    'B': (S3 / 'B_soft_fixed', S3 / 'B_soft_fixed/testing'),
}
DOMAINS = ['Japan', 'India', 'United_States', 'Norway', 'new_Czech',
           'new_China_Drone', 'new_China_MotorBike']


def read_json(path):
    return json.loads(path.read_text())


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False) + '\n')


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_sources(left, right):
    common = sorted({p.relative_to(left) for p in left.rglob('*.py')}
                    & {p.relative_to(right) for p in right.rglob('*.py')})
    equal = [str(p) for p in common if (left / p).read_bytes() == (right / p).read_bytes()]
    changed = [str(p) for p in common if str(p) not in equal]
    return dict(common_files=len(common), identical=equal, changed=changed)


def ast_definition(path, name):
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if getattr(n, 'name', None) == name)
    return ast.dump(node, include_attributes=False)


def main():
    evidence, results, domains, trajectories = {}, [], [], []
    configs, evaluations, audits = {}, {}, {}
    for key, (run, testing) in RUNS.items():
        config = configs[key] = read_json(run / 'run_config.json')
        evaluations[key] = read_json(testing / 'evaluation_config.json')
        best = read_json(run / 'best_checkpoint.json')
        completion = read_json(run / 'completion.json')
        test_completion = read_json(testing / 'completion.json')
        epochs = list(csv.DictReader((run / 'metrics/metrics_epoch.csv').open()))
        audit = audits[key] = [json.loads(s) for s in (run / 'epoch_audit.jsonl').read_text().splitlines()]
        test_rows = list(csv.DictReader((testing / 'summary.csv').open()))
        minimum = min(epochs, key=lambda r: float(r['val_loss']))
        summary = dict(id=key, experiment=config['experiment'],
                       selected_epoch=best['epoch'], best_val_loss=best['val_loss'])
        for name, selected in [('avg7', DOMAINS), ('source3', DOMAINS[:3]), ('target4', DOMAINS[3:])]:
            selected_rows = [r for r in test_rows if r['domain'] in selected]
            for metric in ['voc_map50', 'coco_map50', 'coco_map50_95']:
                summary[f'{name}_{metric}_percent'] = float(np.mean([float(r[metric]) for r in selected_rows]) * 100)
        summary.update(train_batch_hours=sum(float(r['train_time_s']) for r in epochs) / 3600,
                       summed_epoch_hours=sum(float(r['epoch_time_s']) for r in epochs) / 3600,
                       peak_memory_gb=max(float(r['peak_mem_GB']) for r in epochs))
        if (run / 'timing.json').exists():
            summary['process_training_hours'] = read_json(run / 'timing.json')['training_s'] / 3600
        else:
            summary['process_training_hours'] = ''
        results.append(summary)
        log_path = run / 'training.log' if key != 'L' else S1 / 'launch_logs/R5_latent_unique.log'
        log_text = log_path.read_text()
        matches = re.findall(r'\{"epoch": 1, "step": 1, .*?\}', log_text)
        first_batch = json.loads(matches[0]) if matches else None
        evidence[key] = dict(
            run=str(run.relative_to(ROOT)), testing=str(testing.relative_to(ROOT)),
            completion=completion, test_completion=test_completion,
            epoch_records=len(epochs), audit_records=len(audit),
            epoch_sequence_complete=[int(r['epoch']) for r in epochs] == list(range(1, 101)),
            audit_sequence_complete=[r['epoch'] for r in audit] == list(range(1, 101)),
            total_steps=sum(int(r['steps']) for r in epochs),
            total_image_appearances=sum(r['images_seen'] for r in audit),
            every_epoch_full_budget=all(int(r['steps']) == 1062 for r in epochs)
                and all(r['images_seen'] == 12742 and r['validation_images'] == 1592
                        and r['domain_images'] == [5913, 6829] for r in audit),
            best_matches_csv=(int(minimum['epoch']) == best['epoch']
                              and float(minimum['val_loss']) == best['val_loss']),
            first_val_loss=float(epochs[0]['val_loss']), first_batch=first_batch,
            discriminator_updates=[sum(r['discriminator_updates'][i] for r in audit)
                                   for i in range(config['discriminators'])],
            resume_arguments_in_training_starts=sum('--resume' in s for s in log_text.splitlines()
                                                   if s.startswith('START ')),
            training_starts=[s for s in log_text.splitlines() if s.startswith('START ')],
            cluster_cache_files=[p.name for p in sorted((run / 'domain_cache').glob('epoch_*.npz'))],
            all_refresh_epochs_zero=all(r.get('last_refresh_epoch', 0) == 0 for r in audit),
            all_refresh_times_zero=all(r.get('refresh_time_s', 0.) == 0 for r in audit),
        )
        evidence[key]['summary_matches_domain_metrics'] = all(
            float(row[column]) == read_json(testing / row['domain'] / 'metrics.json')[family][metric]
            for row in test_rows
            for column, family, metric in [('voc_map50', 'voc', 'map50'),
                                           ('coco_map50', 'coco', 'map50'),
                                           ('coco_map50_95', 'coco', 'map50_95')])
        for row in test_rows:
            domains.append(dict(id=key, **row))
        for row in epochs:
            trajectories.append(dict(id=key, **row))

    evidence['config_comparison'] = {}
    for left, right in [('L', 'K'), ('K', 'B'), ('L', 'M2'), ('K', 'A'), ('A', 'B')]:
        common = sorted(configs[left].keys() & configs[right].keys())
        evidence['config_comparison'][f'{left}_vs_{right}'] = dict(
            identical_fields=[k for k in common if configs[left][k] == configs[right][k]],
            changed_fields={k: [configs[left][k], configs[right][k]]
                            for k in common if configs[left][k] != configs[right][k]},
            only_left=sorted(configs[left].keys() - configs[right].keys()),
            only_right=sorted(configs[right].keys() - configs[left].keys()),
        )
    fields = sorted(set().union(*(configs[k] for k in ['L', 'K', 'B'])))
    write_csv('settings.csv', [dict(field=f, **{
        key: json.dumps(configs[key][f], ensure_ascii=False) if f in configs[key] else '<not recorded>'
        for key in ['L', 'K', 'B']}) for f in fields])
    evidence['evaluation_comparison'] = {}
    for left, right in [('L', 'K'), ('K', 'B')]:
        common = sorted(evaluations[left].keys() & evaluations[right].keys())
        evidence['evaluation_comparison'][f'{left}_vs_{right}'] = dict(
            identical_fields=[k for k in common if evaluations[left][k] == evaluations[right][k]],
            changed_fields={k: [evaluations[left][k], evaluations[right][k]]
                            for k in common if evaluations[left][k] != evaluations[right][k]})

    snapshots = [p / 'source_snapshot' for p in [S1, S2, S3]]
    evidence['source_comparison'] = dict(
        S1_vs_S2=compare_sources(snapshots[0], snapshots[1]),
        S2_vs_S3=compare_sources(snapshots[1], snapshots[2]),
        S1_standard_vs_S2_decoder_identical=(T1 / 'source_snapshot/utils/utils_bbox.py').read_bytes()
            == (snapshots[1] / 'standard_utils_bbox.py').read_bytes(),
        S1_standard_vs_S2_evaluator_identical=(T1 / 'source_snapshot/utils/comparison_evaluation.py').read_bytes()
            == (snapshots[1] / 'utils/comparison_evaluation.py').read_bytes(),
    )
    definitions = ['prepare_data', 'DomainDataset', 'domain_collate', 'pooled_objects',
                   'mined_triplet', 'domain_triplet']
    evidence['shared_training_definitions'] = {
        name: len({ast_definition(s / 'utils/comparison_training.py', name) for s in snapshots}) == 1
        for name in definitions}
    evidence['input_dependent_audits'] = {
        'all_five_valid_anchor_sequences_equal': all(
            [r['valid_triplet_anchors'] for r in audits[key]]
            == [r['valid_triplet_anchors'] for r in audits['L']] for key in audits),
        'K_A_B_label_samples_equal': all(
            [r.get('label_samples') for r in audits[key]]
            == [r.get('label_samples') for r in audits['K']] for key in ['A', 'B']),
    }
    old_snapshot = ROOT / 'stage2-k-way/kway_comparison_60ep_seed42_20261014/source_snapshot'
    evidence['stage2_parity_scope'] = dict(
        recorded=read_json(old_snapshot.parent / 'reproduction_audit_20261015/parity_results.json'),
        checked_old_vs_100ep_sources={f: (old_snapshot / f).read_bytes() == (snapshots[1] / f).read_bytes()
            for f in ['new_experiments/kway_domain/training.py', 'utils/comparison_training.py',
                      'nets/yolo.py', 'nets/backbone.py', 'nets/yolo_training.py', 'nets/maddg.py',
                      'utils/dataloader.py', 'utils/callbacks.py']})
    replay = read_json(S3 / 'audits/reproducibility_20261017/controlled_replay_comparison.json')
    evidence['recorded_200_step_replays'] = {
        name: dict(steps=value['steps'], all_sections_exact=value['all_sections_exact'],
                   model=value['sections']['model'], best_val_loss=value['best_val_loss'])
        for name, value in replay.items()}
    evidence['recorded_environments'] = {
        'S1_python_path': read_json(S1 / 'launch_manifest.json')['python'],
        'S2': read_json(S2 / 'run_manifest.json')['environment'],
        'S3_python_path': read_json(S3 / 'run_manifest.json')['python'],
    }

    with np.load(RUNS['B'][0] / 'domain_cache/epoch_000.npz', allow_pickle=False) as f:
        cache = {k: f[k].copy() for k in f.files}
    d, q = cache['distances'], cache['soft']
    logits = -d / float(cache['temperature'])
    logits -= logits.max(1, keepdims=True)
    expected = np.exp(logits)
    expected /= expected.sum(1, keepdims=True)
    expected = expected.astype(np.float32)
    paths = read_json(RUNS['B'][0] / 'domain_cache/image_index.json')
    initial = ROOT / 'stage0-latent_domain_analysis'
    metadata = list(csv.DictReader((initial / 'features/metadata.csv').open()))
    source_index = {str(Path(row['image_path']).resolve()): i for i, row in enumerate(metadata)}
    raw = np.load(initial / 'features/style_features.npy', allow_pickle=False)
    mean = np.load(initial / 'results/scaler_mean.npy', allow_pickle=False)
    scale = np.load(initial / 'results/scaler_scale.npy', allow_pickle=False)
    centers = np.load(initial / 'results/cluster_centers.npy', allow_pickle=False)
    features = (raw[[source_index[p] for p in paths]].astype(np.float64) - mean) / scale
    current_distances = np.stack([np.square(features - center).sum(1) for center in centers], axis=1)
    owners = {}
    for line in (initial / 'domain_splits/combined_train.txt').read_text().splitlines():
        for domain, part in enumerate(line.split('&')):
            owners[str(Path(part.split()[0]).resolve())] = domain
    evidence['B_cache'] = dict(
        images=len(paths), distances_shape=list(d.shape), soft_shape=list(q.shape),
        temperature=float(cache['temperature']),
        temperature_matches_half_median=float(cache['temperature']) == .5 * float(np.median(np.abs(d[:, 0] - d[:, 1]))),
        soft_matches_saved_distances=np.array_equal(q, expected),
        hard_matches_argmin=np.array_equal(cache['hard'], d.argmin(1)),
        hard_matches_domain_splits=np.array_equal(cache['hard'], np.array([owners[p] for p in paths])),
        current_stage0_distances_equal_cached=np.array_equal(current_distances, d),
        image_paths_are_sorted=paths == sorted(paths),
        unique_paths=len(set(paths)), soft_row_sum_max_error=float(np.abs(q.sum(1) - 1).max()),
        hard_counts=np.bincount(cache['hard'], minlength=2).tolist(),
        soft_mass=q.astype(np.float64).sum(0).tolist(),
        mean_max_probability=float(q.max(1).mean()),
        max_probability_quantiles=np.quantile(q.max(1), [0., .1, .25, .5, .75, .9, 1.]).tolist(),
        mean_target_entropy=float(-(q.astype(np.float64) * np.log(np.maximum(q.astype(np.float64), 1e-300))).sum(1).mean()),
        target_scope_only_sources=all(
            any('/' + c + '/' in p for c in ['Japan', 'India', 'United_States']) for p in paths),
    )
    with np.load(RUNS['A'][0] / 'domain_cache/epoch_000.npz', allow_pickle=False) as f:
        evidence['B_cache']['A_B_initial_cache_identical'] = all(
            np.array_equal(cache[k], f[k]) for k in cache)

    contrasts = []
    indexed = {r['id']: r for r in results}
    for left, right, meaning in [('L', 'K', 'cross-stage module replacement'),
                               ('M2', 'K', 'stage2 module replacement'),
                               ('K', 'B', 'cross-stage hard to soft'),
                               ('A', 'B', 'stage3 hard to soft'),
                               ('L', 'M2', 'same-method multi repeat'),
                               ('K', 'A', 'same-method hard kway repeat')]:
        row = dict(comparison=f'{right}-{left}', meaning=meaning)
        for field in indexed[left]:
            if '_percent' in field:
                row[field.replace('_percent', '_pp')] = indexed[right][field] - indexed[left][field]
        contrasts.append(row)
    diffs = []
    for old, new in [
        (snapshots[0] / 'nets/maddg.py', snapshots[1] / 'nets/maddg.py'),
        (snapshots[0] / 'utils/comparison_training.py', snapshots[1] / 'new_experiments/kway_domain/training.py'),
        (snapshots[1] / 'new_experiments/kway_domain/training.py', snapshots[2] / 'new_experiments/stage3_soft_online/training.py'),
    ]:
        diffs.extend(difflib.unified_diff(old.read_text().splitlines(True), new.read_text().splitlines(True),
                                        fromfile=str(old.relative_to(ROOT)), tofile=str(new.relative_to(ROOT))))
    (OUT / 'source_differences.diff').write_text(''.join(diffs))
    write_json('evidence.json', evidence)
    write_csv('results.csv', results)
    write_csv('domain_results.csv', domains)
    write_csv('contrasts.csv', contrasts)
    write_csv('epoch_trajectory.csv', trajectories)
    print(json.dumps(dict(results=results, contrasts=contrasts, cache=evidence['B_cache'],
                          input_audits=evidence['input_dependent_audits']), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
