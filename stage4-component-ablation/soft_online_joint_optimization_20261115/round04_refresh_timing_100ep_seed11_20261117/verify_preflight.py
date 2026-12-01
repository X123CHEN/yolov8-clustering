"""Verify timing-only presets and the configured refresh boundaries."""
import ast
import difflib
import importlib.util
import json
from pathlib import Path
import sys

suite = Path(__file__).resolve().parent
snapshot = suite/'source_snapshot'
sys.path.insert(0,str(snapshot))
from component_config import resolve
from new_experiments.component_ablation.latent_domain import refresh_due


def main():
    manifest = json.loads((suite/'run_manifest.json').read_text())
    previous = Path(manifest['source_dependency_reference'])
    assert manifest['success_threshold'] == .415
    inherited = previous.parent/'checks/final_audit.json'
    assert json.loads(inherited.read_text())['passed']
    files = ['train_components.py','yolo.py']
    for name in ['nets','utils','new_experiments']:
        files.extend(str(p.relative_to(previous)) for p in (previous/name).rglob('*.py'))
    for path in files:
        assert (snapshot/path).read_bytes() == (previous/path).read_bytes(),path
    for script in list(suite.glob('*.py'))+[snapshot/'component_config.py',snapshot/'joint_report.py']:
        ast.parse(script.read_text())
    metadata = {'experiment','title','gpu','reference_experiment','change_summary','hypothesis'}
    results = []
    for path in sorted((suite/'configs').glob('*.json')):
        config = json.loads(path.read_text())
        base = json.loads((suite/'baseline'/f"{config['reference_experiment']}.json").read_text())
        differences = {k:[base.get(k),config.get(k)] for k in set(base)|set(config)
                       if k not in metadata and base.get(k)!=config.get(k)}
        warmup = config['online_warmup_epochs'];interval = config['online_refresh_interval']
        assert warmup in (20,23) and interval == 10
        assert differences == {'online_warmup_epochs':[25,warmup]}
        assert resolve(config['experiment']) == config
        assert config['online_target_update_rate'] == .5
        assert config['adversarial_weight'] == .029158658325890714
        last = 0;events = []
        for completed in range(100):
            if refresh_due(completed,warmup,interval,last):
                events.append(completed);last = completed
                assert not refresh_due(completed,warmup,interval,last)
        assert events == list(range(warmup,100,10))
        assert all(e+1 <= 100 for e in events)
        results.append(dict(experiment=config['experiment'],only_algorithm_change=differences,
                            expected_refresh_epochs=events,next_training_epochs=[e+1 for e in events],
                            first50_refresh_epochs=[e for e in events if e<50]))
    spec = importlib.util.spec_from_file_location('joint_report',snapshot/'joint_report.py')
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.report(suite)
    result = json.loads((suite/'result_summary.json').read_text())
    assert result['success_threshold'] == .415 and not result['goal_reached']
    overview = (suite.parent/'实验总览.md').read_text()
    assert 'round01/J02' in overview and 'round04/J16' in overview and '41.5%' in overview
    verification = dict(passed=True,success_threshold=.415,source_files_byte_equal=len(files),
                        inherited_final_audit=str(inherited),configured_schedule_checks=results)
    (suite/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
    patch = ''.join(difflib.unified_diff((previous/'component_config.py').read_text().splitlines(True),
                                        (snapshot/'component_config.py').read_text().splitlines(True),
                                        fromfile='round03/component_config.py',tofile='round04/component_config.py'))
    (suite/'config_changes.patch').write_text(patch)
    print(json.dumps(verification,ensure_ascii=False))


if __name__ == '__main__':
    main()
