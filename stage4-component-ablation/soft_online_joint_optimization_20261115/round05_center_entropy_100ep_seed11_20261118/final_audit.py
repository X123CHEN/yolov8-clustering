"""Verify full training, source checkpoint selection, exposure, and standard evaluation."""
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

suite = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    manifest = read(suite/'run_manifest.json')
    assert read(suite/'status.json')['complete']
    assert read(suite/'verification.json')['passed']
    assert read(suite/'checks/epoch050_state_verification.json')['passed']
    assert read(suite/'checks/epoch100_audit.json')['passed']
    protocol = manifest['historical_evaluation']
    protocol_keys = ['confidence_mode','confidence','nms_iou','score_threshold','input_shape',
                     'letterbox','tta','classes','coordinates','test_list_sha256','decoder_sha256']
    domains = manifest['evaluation']['domains']
    t02 = suite.parents[1]/'soft_online_tuning/round01_100ep_seed11_20261024/T02_soft_fixed_adv2'
    t02metrics = {r['domain']:float(r['voc_map50']) for r in rows(t02/'testing/summary.csv')}
    results, domain_rows = [], []
    for path in sorted((suite/'configs').glob('*.json')):
        config = read(path); name = config['experiment']; folder = suite/name
        runtime = read(folder/'run_config.json')
        assert runtime['resolved_components'] == config
        assert runtime['epochs'] == 100 and runtime['seed'] == 11 and not runtime['smoke_steps']
        assert config['soft_assignment'] and config['online_clustering'] and config['online_center_fit'] == 'soft'
        done = read(folder/'completion.json'); assert done['epochs_completed'] == 100 and not done['smoke_test']
        metrics = rows(folder/'metrics/metrics_epoch.csv')
        assert [int(r['epoch']) for r in metrics] == list(range(1,101))
        assert all(int(r['steps']) == 1062 for r in metrics)
        assert all(math.isfinite(float(r[k])) for r in metrics for k in
                   ['train_loss','val_loss','loss_yolo','loss_triplet','loss_critic','loss_generator'])
        best = read(folder/'best_checkpoint.json')
        minimum = min(metrics,key=lambda r:float(r['val_loss']))
        assert best['epoch'] == int(minimum['epoch']) and best['val_loss'] == float(minimum['val_loss'])
        state = torch.load(folder/'epoch_100_state.pt',map_location='cpu')
        assert state['epoch'] == 100 and state['global_step'] == state['ema_updates'] == 106200
        assert state['latent_domain']['center_temperature_ratio']==config['online_center_temperature_ratio']
        critic_steps = {int(v['step']) for opt in state['critic_optimizers'] for v in opt['state'].values()}
        assert critic_steps == {106200}
        last = torch.load(folder/'last_epoch_weights.pth',map_location='cpu')
        assert last.keys() == state['ema'].keys() and all(torch.equal(last[k],state['ema'][k]) for k in last)
        selected = torch.load(folder/'best_epoch_weights.pth',map_location='cpu')
        assert selected.keys() == last.keys() and all(selected[k].shape == last[k].shape for k in last)
        assert all(torch.isfinite(t).all() for t in selected.values() if torch.is_floating_point(t))
        del state,last,selected
        audits = [json.loads(x) for x in (folder/'epoch_audit.jsonl').read_text().splitlines()]
        assert len(audits) == 100
        refreshes = list(range(config['online_warmup_epochs'],100,config['online_refresh_interval']))
        for row in audits:
            expected = max([e for e in refreshes if e < row['epoch']],default=0)
            assert row['last_refresh_epoch'] == expected and row['target_temperature'] == runtime['temperature']
            assert row['discriminator_updates'] == [1062] and row['images_seen'] == 12742
        fit_iterations = []
        for e in refreshes:
            fit = read(folder/f'domain_cache/soft_fit_{e:03d}.json')
            assert fit['temperature']==runtime['temperature']*config['online_center_temperature_ratio']
            assert fit['converged'] and fit['center_distance'] > 1e-3 and min(fit['soft_mass']) > 1
            assert np.isfinite(fit['objective']).all() and np.max(np.diff(fit['objective'])) <= 1e-6
            fit_iterations.append(fit['iterations'])
        evaluation = read(folder/'testing/evaluation_config.json')
        assert all(evaluation[k] == protocol[k] for k in protocol_keys)
        assert Path(evaluation['weights']) == folder/'best_epoch_weights.pth'
        assert evaluation['strict_load'] and evaluation['smoke_limit'] == 0 and evaluation['domains'] == domains
        completion = read(folder/'testing/completion.json')
        assert completion['images'] == 9433 and completion['domains_completed'] == 7 and not completion['smoke_test']
        actual = {r['domain']:r for r in rows(folder/'testing/summary.csv')}
        reference = Path(manifest['direct_references'][name])
        ref = {r['domain']:float(r['voc_map50']) for r in rows(reference/'testing/summary.csv')}
        assert set(actual) == set(domains)
        counts = 0
        for domain in domains:
            folder_domain = folder/'testing'/domain
            data = read(folder_domain/'metrics.json')
            gt_ids = {f.stem for f in (folder_domain/'ground-truth').glob('*.txt')}
            pred_ids = {f.stem for f in (folder_domain/'detection-results').glob('*.txt')}
            count = int(actual[domain]['images'])
            assert len(gt_ids) == count and gt_ids == pred_ids and data['images'] == count
            ap = float(actual[domain]['voc_map50'])
            assert ap == data['voc']['map50']
            assert abs(ap - sum(v['ap50'] for v in data['voc']['per_class'].values())/4) < 1e-12
            counts += count
            domain_rows.append(dict(experiment=name,domain=domain,images=count,voc_map50=ap,
                                    reference_voc_map50=ref[domain],delta_pp=(ap-ref[domain])*100,
                                    t02_voc_map50=t02metrics[domain],delta_t02_pp=(ap-t02metrics[domain])*100))
        assert counts == 9433
        result = dict(experiment=name,reference=reference.name,selected_epoch=best['epoch'],
                      selected_refreshes=[e for e in refreshes if e < best['epoch']],
                      selected_epochs_using_new_targets=max(0,best['epoch']-config['online_warmup_epochs']),optimizer_steps=106200,
                      center_fit_iteration_range=[min(fit_iterations),max(fit_iterations)])
        result['selected_online_exposure'] = bool(result['selected_refreshes'])
        for key,ds in [('all7',domains),('source3',manifest['evaluation']['source_domains']),
                       ('target4',manifest['evaluation']['target_domains'])]:
            ap = sum(float(actual[d]['voc_map50']) for d in ds)/len(ds)
            result[key+'_voc_map50'] = ap
            result[key+'_delta_reference_pp'] = 100*(ap-sum(ref[d] for d in ds)/len(ds))
            result[key+'_delta_t02_pp'] = 100*(ap-sum(t02metrics[d] for d in ds)/len(ds))
        result['goal_reached'] = result['selected_online_exposure'] and result['all7_voc_map50'] >= manifest['success_threshold']
        results.append(result)
    audit = dict(passed=True,goal_reached=any(r['goal_reached'] for r in results),
                 evaluations=4,images_per_evaluation=9433,training_epochs_per_group=100,
                 optimizer_steps_per_group=106200,standard_protocol_equal=True,results=results)
    (suite/'checks/final_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    with (suite/'final_domain_comparison.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(domain_rows[0]));writer.writeheader();writer.writerows(domain_rows)
    print(json.dumps(audit,ensure_ascii=False))


if __name__ == '__main__':
    main()
