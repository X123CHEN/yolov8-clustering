"""Check neutral behavior and separate fitting/supervision temperatures on real source caches."""
import ast
import contextlib
import difflib
import importlib.util
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch

suite = Path(__file__).resolve().parent
snapshot = suite/'source_snapshot'
sys.path.insert(0,str(snapshot))
from component_config import resolve
from new_experiments.component_ablation.latent_domain import membership, soft_domain_loss


def load(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def main():
    manifest = json.loads((suite/'run_manifest.json').read_text())
    previous = Path(manifest['source_dependency_reference'])
    assert json.loads((previous.parent/'checks/final_audit.json').read_text())['passed']
    assert manifest['success_threshold'] == .415
    for script in list(suite.glob('*.py'))+list((snapshot/'new_experiments/component_ablation').glob('*.py')):
        ast.parse(script.read_text())
    changed = {'new_experiments/component_ablation/latent_domain.py','new_experiments/component_ablation/training.py'}
    unchanged = 0
    for directory in ['nets','utils','new_experiments']:
        for path in (previous/directory).rglob('*.py'):
            relative = str(path.relative_to(previous))
            if relative not in changed:
                assert path.read_bytes() == (snapshot/relative).read_bytes(),relative
                unchanged += 1
    old = load('previous_latent',previous/'new_experiments/component_ablation/latent_domain.py')
    new = load('current_latent',snapshot/'new_experiments/component_ablation/latent_domain.py')
    metadata = {'experiment','title','gpu','reference_experiment','change_summary','hypothesis'}
    configurations = []
    reference_data = {}
    for path in sorted((suite/'configs').glob('*.json')):
        config = json.loads(path.read_text())
        baseline = json.loads((suite/'baseline'/f"{config['reference_experiment']}.json").read_text())
        difference = {k:[baseline.get(k,1.) if k=='online_center_temperature_ratio' else baseline.get(k),config.get(k)]
                      for k in set(config)|set(baseline) if k not in metadata and baseline.get(k)!=config.get(k)}
        ratio = config['online_center_temperature_ratio']
        assert difference == {'online_center_temperature_ratio':[1.,ratio]}
        assert ratio in (.75,1.25) and resolve(config['experiment']) == config
        assert config['temperature_multiplier'] == .5 and config['temperature_mode'] == 'fixed'
        assert config['online_warmup_epochs'] == 25 and config['online_target_update_rate'] == .5
        reference = Path(manifest['direct_references'][config['experiment']])
        key = str(reference)
        if key not in reference_data:
            paths = json.loads((reference/'domain_cache/image_index.json').read_text())
            with np.load(reference/'domain_cache/epoch_000.npz') as data:
                owners = dict(zip(paths,data['hard'].tolist()))
                initial_soft = data['soft'].copy()
            features = np.load(reference/'domain_cache/current_style_features.npy')
            reference_data[key] = paths,owners,initial_soft,features
        configurations.append((config,reference_data[key]))
    # Compare the exact refresh path at neutral ratio 1, including external K-means and target mixing.
    config,(paths,owners,initial_soft,features) = configurations[0]
    project = Path(manifest['project'])
    base = old.DomainTargetCache(project,paths,owners,suite/'checks/neutral_old','soft','online',
                                temperature_mode='fixed',target_update_rate=.5,center_fit='soft')
    neutral = new.DomainTargetCache(project,paths,owners,suite/'checks/neutral_new','soft','online',
                                   temperature_mode='fixed',target_update_rate=.5,center_fit='soft',center_temperature_ratio=1.)
    assert np.array_equal(base.soft,neutral.soft) and np.array_equal(base.centers,neutral.centers)
    raw = features*base.scale+base.mean
    old.extract_style_features = lambda *args: raw
    new.extract_style_features = lambda *args: raw
    with contextlib.redirect_stdout(io.StringIO()):
        base.refresh(None,95,12,0);neutral.refresh(None,95,12,0)
    for name in ['soft','hard','centers']:
        assert np.array_equal(getattr(base,name),getattr(neutral,name)),name
    results = []
    for config,(paths,owners,initial_soft,features) in configurations:
        name = config['experiment'];ratio = config['online_center_temperature_ratio']
        cache = new.DomainTargetCache(project,paths,owners,suite/'checks'/name,'soft','online',
                                     temperature_mode='fixed',target_update_rate=.5,center_fit='soft',
                                     center_temperature_ratio=ratio)
        assert np.array_equal(cache.soft,initial_soft)
        raw_current = features*cache.scale+cache.mean
        new.extract_style_features = lambda *args: raw_current
        with contextlib.redirect_stdout(io.StringIO()):
            event = cache.refresh(None,95,12,0)
        fit = json.loads((cache.folder/'soft_fit_095.json').read_text())
        assert fit['temperature'] == 111.03002952565828*ratio
        assert fit['converged'] and min(fit['soft_mass'])>1 and fit['center_distance']>1e-3
        assert np.max(np.diff(fit['objective']))<=1e-6
        with np.load(cache.folder/'epoch_095.npz') as data:
            assert float(data['temperature']) == 111.03002952565828
            assert float(data['center_fit_temperature']) == fit['temperature']
            expected = (.5*initial_soft+.5*membership(data['distances'],float(data['temperature'])).astype(np.float32)).astype(np.float32)
            assert np.array_equal(data['soft'],expected)
            assert np.allclose(data['soft'].sum(1),1.,atol=2e-7)
        tensor = torch.randn(12,8,requires_grad=True)
        loss,_ = soft_domain_loss(torch.nn.Linear(8,2),tensor,torch.from_numpy(cache.soft[:12].copy()),1.)
        loss.backward();assert torch.isfinite(tensor.grad).all() and float(tensor.grad.norm())>0
        results.append(dict(experiment=name,ratio=ratio,supervision_temperature=cache.temperature,
                            fit_temperature=fit['temperature'],fit_iterations=fit['iterations'],
                            center_distance=fit['center_distance'],objective_start=fit['objective'][0],
                            objective_end=fit['objective'][-1],initial_targets_exact=True,mixing_error=0.))
    patch = ''
    for relative in sorted(changed|{'component_config.py'}):
        patch += ''.join(difflib.unified_diff((previous/relative).read_text().splitlines(True),
                                            (snapshot/relative).read_text().splitlines(True),
                                            fromfile='round04/'+relative,tofile='round05/'+relative))
    (suite/'changes.patch').write_text(patch)
    report = load('joint_report',snapshot/'joint_report.py');report.report(suite)
    verification = dict(passed=True,success_threshold=.415,neutral_refresh_exact=True,
                        unchanged_source_files=unchanged,
                        source_input='Existing full-source epoch95 descriptors; extractor replaced for CPU pipeline verification only; no detector optimization.',
                        results=results)
    (suite/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(verification,ensure_ascii=False))


if __name__ == '__main__':
    main()
