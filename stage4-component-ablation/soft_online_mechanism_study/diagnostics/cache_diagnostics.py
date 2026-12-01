"""Inventory completed experiments and analyze saved source-domain targets."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
TUNING = ROOT.parent / 'soft_online_tuning'
OUT = ROOT / 'results/cache_diagnostics'
OUT.mkdir(parents=True, exist_ok=True)


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def csv_write(path, rows):
    if rows:
        with path.open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def entropy(q):
    return -(q * np.log(np.maximum(q, 1e-30))).sum(1)


def js(a, b):
    return entropy((a + b) / 2) - (entropy(a) + entropy(b)) / 2


def membership(d, t):
    z = -d / t
    q = np.exp(z - z.max(1, keepdims=True))
    return q / q.sum(1, keepdims=True)


def main():
    metadata = list(csv.DictReader((PROJECT / 'stage0-latent_domain_analysis/features/metadata.csv').open()))
    by_path = {str(Path(r['image_path']).resolve()): r for r in metadata}
    inventory, summaries, composition, representatives, trajectories, gradients = [], [], [], [], [], []
    experiment_paths = {}
    for tag in ['T02', 'T09', 'T19', 'T29', 'T30', 'T35', 'T36', 'T37']:
        folder, = TUNING.glob(f'round*/{tag}_*')
        experiment_paths[tag] = str(folder)
        config, done, evaluation, best = [read(folder / n) for n in
            ['run_config.json', 'completion.json', 'testing/completion.json', 'best_checkpoint.json']]
        assert done['epochs_completed'] == 100 and not done['smoke_test']
        assert evaluation['images'] == 9433 and evaluation['domains_completed'] == 7 and not evaluation['smoke_test']
        metrics = list(csv.DictReader((folder / 'metrics/metrics_epoch.csv').open()))
        selected = min(metrics, key=lambda r: float(r['val_loss']))
        assert len(metrics) == 100 and int(selected['epoch']) == best['epoch']
        paths = read(folder / 'domain_cache/image_index.json')
        assert len(paths) == 12742 and set(paths) == set(by_path)
        countries = np.array([by_path[p]['country'] for p in paths])
        classes = np.array([[any(int(b[4]) == k for b in json.loads(by_path[p]['boxes_json']))
                             for k in range(4)] for p in paths])
        files = sorted((folder / 'domain_cache').glob('epoch_*.npz'))
        epochs = [int(p.stem.split('_')[1]) for p in files]
        expected = [0] + (list(range(config['warmup_epochs'], 100, config['refresh_interval']))
                          if config['online_clustering'] else [])
        assert epochs == expected
        inventory.append(dict(experiment=tag, path=str(folder), selected_epoch=best['epoch'],
            selected_refreshes=[e for e in epochs if 0 < e < best['epoch']],
            checkpoints=[str(p) for p in folder.glob('*.pth')] + [str(p) for p in folder.glob('*.pt')],
            refresh_caches=epochs, historical_refresh_checkpoints_available=False,
            retained_feature_epoch=epochs[-1] if (folder/'domain_cache/current_style_features.npy').exists() else None,
            feature_model=config.get('online_feature_model', 'not_used_fixed_targets'), source_snapshot=str(folder.parent/'source_snapshot')))
        prev = None
        for file, epoch in zip(files, epochs):
            with np.load(file) as c:
                centers, hard, q, d = [c[k].copy() for k in ['centers', 'hard', 'soft', 'distances']]
                temp = float(c['temperature'])
            assert d.shape == q.shape == (12742, 2) and np.isfinite(d).all()
            assert np.allclose(q.sum(1), 1) and np.array_equal(hard, d.argmin(1))
            fresh = membership(d, temp)
            rate = config['online_target_update_rate'] if epoch else 1.
            assert np.allclose(q, fresh if prev is None else (1-rate)*prev['q']+rate*fresh, atol=1e-7)
            swapped = prev is not None and np.mean(hard != prev['hard']) > np.mean(1-hard != prev['hard'])
            if swapped:
                centers, q, d, fresh, hard = centers[::-1], q[:, ::-1], d[:, ::-1], fresh[:, ::-1], 1-hard
            nearest, margin, h = d.min(1), np.abs(d[:, 0]-d[:, 1]), entropy(q)
            far = nearest >= np.quantile(nearest, .95)
            row = dict(experiment=tag, epoch=epoch, selected_epoch=best['epoch'],
                used_by_selected_checkpoint=bool(epoch < best['epoch']), temperature=temp,
                fresh_entropy=float(entropy(fresh).mean()), target_entropy=float(h.mean()),
                mean_max_probability=float(q.max(1).mean()), max_probability_p10=float(np.quantile(q.max(1), .1)),
                max_probability_p90=float(np.quantile(q.max(1), .9)),
                cluster0_size=int((hard==0).sum()), cluster1_size=int((hard==1).sum()),
                nearest_mean=float(nearest.mean()), nearest_p95=float(np.quantile(nearest, .95)),
                margin_median=float(np.median(margin)),
                far_high_confidence_fraction=float((fresh.max(1)[far] >= .9).mean()),
                country_nmi=float(normalized_mutual_info_score(countries, hard)),
                ari_previous=1., label_change=0., target_js=0., fresh_vs_previous_js=0.,
                temperature_only_js=0., center0_shift=0., center1_shift=0.,
                soft_argmax_vs_hard=float((q.argmax(1)!=hard).mean()))
            if prev is not None:
                shift = np.linalg.norm(centers-prev['centers'], axis=1)
                row.update(ari_previous=float(adjusted_rand_score(prev['hard'], hard)),
                    label_change=float((hard!=prev['hard']).mean()), target_js=float(js(prev['q'], q).mean()),
                    fresh_vs_previous_js=float(js(prev['q'], fresh).mean()),
                    temperature_only_js=float(js(membership(d, prev['temperature']), fresh).mean()),
                    center0_shift=float(shift[0]), center1_shift=float(shift[1]))
            summaries.append(row)
            for k in range(2):
                ids = np.flatnonzero(hard == k)
                for country in sorted(set(countries)):
                    composition.append(dict(experiment=tag, epoch=epoch, cluster=k, kind='country',
                        label=country, count=int((countries[ids]==country).sum()), total=len(ids)))
                for cls, name in enumerate(['D00','D10','D20','D40']):
                    composition.append(dict(experiment=tag, epoch=epoch, cluster=k, kind='image_class_presence',
                        label=name, count=int(classes[ids,cls].sum()), total=len(ids)))
                rankings = {'near_center': ids[np.argsort(nearest[ids])[:4]],
                    'high_entropy': ids[np.argsort(h[ids])[-4:]], 'far_center': ids[np.argsort(nearest[ids])[-4:]]}
                for kind, chosen in rankings.items():
                    for i in chosen:
                        representatives.append(dict(experiment=tag, epoch=epoch, cluster=k, kind=kind,
                            image=paths[i], nearest_distance=float(nearest[i]), entropy=float(h[i]),
                            target_max=float(q[i].max()), fresh_max=float(fresh[i].max())))
            prev = dict(centers=centers, hard=hard, q=q, temperature=temp)
        audits = [json.loads(l) for l in (folder/'epoch_audit.jsonl').read_text().splitlines()]
        by_epoch = {int(r['epoch']):r for r in metrics}
        for audit in audits:
            m = by_epoch[audit['epoch']]
            trajectories.append(dict(experiment=tag, epoch=audit['epoch'], val_loss=float(m['val_loss']),
                detection_loss=float(m['loss_yolo']), domain_loss=float(m['loss_generator']),
                target_entropy=audit.get('target_entropy'), prediction_entropy=audit.get('mean_prediction_entropy'),
                prediction0=audit.get('probability_mean',[None,None])[0],
                prediction1=audit.get('probability_mean',[None,None])[1],
                last_refresh=audit.get('last_refresh_epoch')))
            for g in audit.get('gradient_checks', []):
                gradients.append(dict(experiment=tag, epoch=audit['epoch'], step=g['step'],
                    layer='feat3_20x20', detection_norm=g['detection'], domain_norm=g['domain'],
                    domain_det_ratio=g['domain_det_ratio'], cosine=g.get('domain_det_cosine'), grl=g['grl_coeff']))
    write(OUT/'inventory.json', inventory)
    write(ROOT/'experiment_paths.json', experiment_paths)
    csv_write(OUT/'refresh_metrics.csv',summaries)
    csv_write(OUT/'cluster_composition.csv',composition)
    csv_write(OUT/'representative_images.csv',representatives)
    csv_write(OUT/'training_trajectories.csv',trajectories)
    csv_write(OUT/'detection_domain_gradients.csv',gradients)
    csv_write(OUT/'round15_results.csv',list(csv.DictReader((Path(experiment_paths['T35']).parent/'comparison.csv').open())))
    text = ['# 实验与产物清单', '', '| 实验 | 选权轮次 | 选权前刷新 | 缓存轮次 |', '|---|---:|---|---|']
    for r in inventory:
        text.append(f"| {r['experiment']} | {r['selected_epoch']} | {r['selected_refreshes']} | {r['refresh_caches']} |")
    text += ['', '仅保留best检测EMA、last检测EMA及第100轮training_state。未保存历史刷新前后模型快照，不能恢复第25/35/45/55轮的原始特征或判别器状态。',
        '各刷新轮的中心、硬标签、软目标和距离均可直接分析。current_style_features仅对应最后一次刷新，不代表此前刷新。',
        '已有训练日志提供feat3层检测与经过GRL、损失权重缩放后的域对抗梯度；不涉及FAB验证。',
        '图像类别按是否出现统计，多类别图像可计入多个类别。所有聚类编号在跨时刻比较前对齐。',
        '完整路径和特征来源见results/cache_diagnostics/inventory.json。']
    (ROOT/'experiment_inventory.md').write_text('\n'.join(text)+'\n')
    first = [r for r in summaries if r['experiment'] in ['T19','T29','T30'] and r['epoch'] in [20,25]]
    write(OUT/'first_refresh_summary.json',first)
    write(OUT/'completion.json',dict(experiments=len(inventory), refresh_records=len(summaries), gradient_records=len(gradients)))
    print(json.dumps(first,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
