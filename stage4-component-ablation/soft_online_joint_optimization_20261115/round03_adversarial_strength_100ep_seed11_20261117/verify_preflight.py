"""Check single-variable presets and actual source-target mixing before launching."""
import ast
import difflib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

suite = Path(__file__).resolve().parent
snapshot = suite/'source_snapshot'
sys.path.insert(0,str(snapshot))
from component_config import resolve
from new_experiments.component_ablation.latent_domain import update_soft_targets, membership, soft_domain_loss


def main():
    manifest = json.loads((suite/'run_manifest.json').read_text())
    original = Path(manifest['source_dependency_reference'])
    assert manifest['success_threshold'] == .415
    assert json.loads(Path(manifest['preflight_reference']).read_text())['passed']
    files = ['train_components.py','yolo.py']
    for directory in ['nets','utils','new_experiments']:
        files.extend(str(p.relative_to(original)) for p in (original/directory).rglob('*.py'))
    for relative in files:
        assert (snapshot/relative).read_bytes() == (original/relative).read_bytes(),relative
    for script in list(suite.glob('*.py'))+[snapshot/'component_config.py',snapshot/'joint_report.py']:
        ast.parse(script.read_text())
    metadata = {'experiment','title','gpu','reference_experiment','change_summary','hypothesis'}
    torch.manual_seed(11)
    results = []
    for path in sorted((suite/'configs').glob('*.json')):
        config = json.loads(path.read_text())
        base = json.loads((suite/'baseline'/f"{config['reference_experiment']}.json").read_text())
        differences = {k:[base.get(k),config.get(k)] for k in set(base)|set(config)
                       if k not in metadata and base.get(k)!=config.get(k)}
        assert differences == {'adversarial_weight':[base['adversarial_weight'],config['adversarial_weight']]}
        assert resolve(config['experiment']) == config
        rate = config['online_target_update_rate'];assert rate == .5
        assert config['adversarial_weight'] in (1.5*.014579329162945357,2.5*.014579329162945357)
        reference = Path(manifest['direct_references'][config['experiment']])
        with np.load(reference/'domain_cache/epoch_000.npz') as data:
            previous = data['soft'].copy();temperature = float(data['temperature'])
        formula_errors = []
        for epoch in [25,35,45]:
            with np.load(reference/f'domain_cache/epoch_{epoch:03d}.npz') as data:
                fresh = membership(data['distances'],temperature).astype(np.float32)
            actual = update_soft_targets(previous,fresh,rate)
            expected = ((1-rate)*previous+rate*fresh).astype(np.float32)
            error = float(np.max(np.abs(actual-expected)))
            assert error == 0 and np.isfinite(actual).all() and np.all(actual>=0)
            assert np.allclose(actual.sum(1),1.,atol=2e-7)
            assert np.allclose(actual-previous,rate*(fresh-previous),atol=2e-7)
            formula_errors.append(error);previous = actual
        features = torch.randn(12,8,requires_grad=True)
        head = torch.nn.Linear(8,2)
        targets = torch.from_numpy(previous[:12].copy())
        loss,_ = soft_domain_loss(head,features,targets,1.)
        old_gradient = torch.autograd.grad(base['adversarial_weight']*loss,features,retain_graph=True)[0]
        new_gradient = torch.autograd.grad(config['adversarial_weight']*loss,features,retain_graph=True)[0]
        assert torch.allclose(new_gradient,old_gradient*(config['adversarial_weight']/base['adversarial_weight']),atol=1e-8,rtol=1e-6)
        (config['adversarial_weight']*loss).backward()
        assert torch.isfinite(loss) and features.grad is not None and torch.isfinite(features.grad).all()
        assert float(features.grad.norm())>0
        assert head.weight.grad is not None and float(head.weight.grad.norm())>0
        results.append(dict(experiment=config['experiment'],only_algorithm_change=differences,
                            source_rows=len(previous),max_formula_error=max(formula_errors),
                            gradient_weight_ratio=config['adversarial_weight']/base['adversarial_weight'],
                            actual_soft_ce=float(loss.detach()),feature_gradient_finite=True))
    # Confirm aggregation uses the active threshold and keeps both batches visible.
    spec = importlib.util.spec_from_file_location('joint_report',snapshot/'joint_report.py')
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.report(suite)
    report = json.loads((suite/'result_summary.json').read_text())
    assert report['success_threshold'] == .415 and not report['goal_reached']
    overview = (suite.parent/'实验总览.md').read_text()
    assert '41.5%' in overview and 'round01/J02' in overview and 'round03/J12' in overview
    verification = dict(passed=True,success_threshold=.415,source_files_byte_equal=len(files),
                        inherited_training_checks=manifest['preflight_reference'],
                        inherited_final_audit=str(original.parent/'checks/final_audit.json'),
                        target_mixing_checks=results)
    (suite/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
    differences = ''.join(difflib.unified_diff((original/'component_config.py').read_text().splitlines(True),
                                               (snapshot/'component_config.py').read_text().splitlines(True),
                                               fromfile='round02/component_config.py',tofile='round03/component_config.py'))
    (suite/'config_changes.patch').write_text(differences)
    print(json.dumps(verification,ensure_ascii=False))


if __name__ == '__main__':
    main()
