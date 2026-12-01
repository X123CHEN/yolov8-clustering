"""Check completion evidence for the bounded joint-optimization search."""
from pathlib import Path
import csv
import json
import re

root = Path(__file__).resolve().parent
metadata = {'experiment','title','gpu','reference_experiment','change_summary','hypothesis'}
variables = ['online_center_fit','online_target_update_rate','adversarial_weight',
             'online_warmup_epochs','online_center_temperature_ratio']
results = []; active = []; all_values = []
for number,batch in enumerate(sorted(root.glob('round*'))):
    manifest = json.loads((batch/'run_manifest.json').read_text())
    status = json.loads((batch/'status.json').read_text())
    launch = json.loads((batch/'launch_manifest.json').read_text())
    assert status['complete'] and len(status['jobs']) == 4
    assert json.loads((batch/'verification.json').read_text())['passed']
    assert json.loads((batch/'launch_verification.json').read_text())['passed']
    for artifact in ['epoch050_audit.json','epoch050_state_verification.json',
                     'epoch100_audit.json','final_audit.json']:
        assert json.loads((batch/'checks'/artifact).read_text())['passed']
    for label in ['epoch050','epoch100']:
        assert json.loads((batch/'notifications'/f'{label}.json').read_text())['returncode'] == 0
    with (batch/'hardware.csv').open() as f:
        hardware = [{k.strip():v.strip() for k,v in r.items()} for r in csv.DictReader(f)]
    uuid_by_index = {int(r['index']):r['uuid'] for r in hardware}
    with (batch/'comparison.csv').open() as f:
        comparisons = list(csv.DictReader(f))
    assert len(comparisons) == 4
    for path in sorted((batch/'configs').glob('*.json')):
        config = json.loads(path.read_text());name = config['experiment'];folder = batch/name
        job = launch['jobs'][name]
        baseline = json.loads((batch/'baseline'/f"{config['reference_experiment']}.json").read_text())
        difference = {k for k in set(config)|set(baseline)
                      if k not in metadata and config.get(k)!=baseline.get(k)}
        assert difference == {variables[number]},(name,difference)
        runtime = json.loads((folder/'run_config.json').read_text())
        assert runtime['resolved_components'] == config
        assert config['gpu'] in [4,5,6,7] and job['gpu'] == config['gpu']
        assert job['uuid'] == uuid_by_index[config['gpu']]
        assert runtime['cuda_visible_devices'] == job['uuid']
        assert runtime['epochs'] == 100 and runtime['seed'] == 11
        assert runtime['unique_train_images'] == 12742 and runtime['validation_images'] == 1592
        assert not runtime['smoke_steps'] and config['soft_assignment'] and config['online_clustering']
        assert config['online_center_fit'] == 'soft'
        with (folder/'metrics/metrics_epoch.csv').open() as f:
            metrics = list(csv.DictReader(f))
        assert len(metrics) == 100 and sum(int(r['steps']) for r in metrics) == 106200
        for name_state in ['epoch_025_state.pt','epoch_050_state.pt','epoch_100_state.pt',
                           'training_state.pt','best_epoch_weights.pth','last_epoch_weights.pth']:
            assert (folder/name_state).stat().st_size > 0
        evaluated = json.loads((folder/'testing/completion.json').read_text())
        assert evaluated['images'] == 9433 and evaluated['domains_completed'] == 7
        assert not evaluated['smoke_test']
        results.append(dict(batch=batch.name,experiment=name,only_algorithm_change=variables[number],
                            gpu=config['gpu'],epochs=100,steps=106200,images=9433))
    for row in comparisons:
        all_values.append((float(row['all7_voc_map50']),row['experiment']))
    exit_evidence = json.loads((root/'process_exit_evidence.json').read_text())
    inspected = next(r for r in exit_evidence['scope'] if r['batch']==str(batch))
    assert inspected['controller_pid'] == launch['controller_pid']
    assert inspected['worker_pids'] == {n:j['worker_pid'] for n,j in launch['jobs'].items()}
    assert not exit_evidence['active_experiment_processes']
    assert (batch/'完整结论.md').exists() and (batch/'checks/epoch050_核验.md').exists()
assert len(results) == 20 and not active
best = max(all_values)
assert best == (0.4101899856009536,'J02_student_r050_soft_centers') and best[0] < .415
for path in [root/'README.md',root/'执行约定.md',root/'实验总览.md',root/'收束决策.md']+[b/'完整结论.md' for b in root.glob('round*')]:
    for target in re.findall(r'\]\(([^)]+)\)',path.read_text()):
        assert (path.parent/target).exists(),(path,target)
end = json.loads((root/'completion.json').read_text())
assert not end['goal_reached'] and end['success_threshold'] == .415 and not end['new_batches_pending']
assert end['followup_experiments_without_paired_improvement'] == 16
report = dict(passed=True,threshold_reached=False,
              allowed_stop_condition='No evidence-supported next candidate under current protocol; see 收束决策.md',
              formal_experiments=20,completed_training_epochs=2000,completed_seven_domain_evaluations=20,
              best_experiment=best[1],best_ap50=best[0],gap_pp=(.415-best[0])*100,
              active_processes=active,process_inspection_evidence='process_exit_evidence.json',checks=results)
(root/'closure_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='checks'},ensure_ascii=False))
