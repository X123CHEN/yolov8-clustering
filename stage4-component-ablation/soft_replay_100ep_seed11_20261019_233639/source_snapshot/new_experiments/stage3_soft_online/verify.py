"""Historical hard/fixed parity and source-only four-mode execution checks."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from utils.comparison_training import atomic_json
from new_experiments.stage3_soft_online.latent_domain import EXPERIMENTS, membership, soft_domain_loss


def compare_tensors(left, right, label):
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise AssertionError(f'{label}: keys differ')
        for key in left:
            compare_tensors(left[key], right[key], f'{label}.{key}')
    elif isinstance(left, (list,tuple)):
        if len(left) != len(right):
            raise AssertionError(f'{label}: lengths differ')
        for i,(a,b) in enumerate(zip(left,right)):
            compare_tensors(a,b,f'{label}.{i}')
    elif torch.is_tensor(left):
        if not torch.equal(left,right):
            raise AssertionError(f'{label}: tensors differ, max_abs={(left-right).abs().max()}')
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left,right,err_msg=label)
    elif left != right:
        raise AssertionError(f'{label}: {left!r} != {right!r}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, required=True)
    args = parser.parse_args()
    suite = args.suite.resolve()
    project = Path(json.loads((suite/'run_manifest.json').read_text())['project'])
    wrapper = project/'tools/run_deterministic_parity.py'
    entry = suite/'source_snapshot/run_stage3.py'
    checks = suite/'checks'
    result = dict(passed=False, seed=11, epochs=100)
    atomic_json(suite/'verification.json',result)

    def launch(name, gpu, historical=False):
        module = 'new_experiments.kway_domain.training' if historical else 'new_experiments.stage3_soft_online.training'
        command = [sys.executable,'-u',str(wrapper),str(entry),module,'--experiment',name,
                   '--results_path',str(checks),'--epochs','100','--seed','11',
                   '--batch_size','12','--num_workers','8','--alpha_domain','0.014579329162945357',
                   '--smoke_steps','3']
        if name in ('C_hard_online','D_soft_online'):
            command += ['--smoke_refresh']
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID',
                   OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MPLBACKEND='Agg')
        log = (checks/f'{name}.log').open('wb')
        print('CHECK_LAUNCH',name,'GPU',gpu,flush=True)
        return subprocess.Popen(command,cwd=project,env=env,stdout=log,stderr=subprocess.STDOUT),log

    def finish(name, process, stream):
        try:
            if process.wait():
                raise RuntimeError(f'{name} check failed; see {checks/name}.log')
        finally:
            stream.close()
        print('CHECK_COMPLETE',name,flush=True)

    for name,historical in [('04_latent_kway_unique',True),('A_hard_fixed',False)]:
        process,stream = launch(name,0,historical)
        finish(name,process,stream)
    baseline = torch.load(checks/'04_latent_kway_unique/training_state.pt',map_location='cpu')
    current = torch.load(checks/'A_hard_fixed/training_state.pt',map_location='cpu')
    for key in ('model','ema','ema_updates','optimizer','discriminators','critic_optimizers',
                'global_step','best_val_loss','torch_rng','cuda_rng','numpy_rng','python_rng'):
        compare_tensors(baseline[key],current[key],key)
    old_grads = (checks/'04_latent_kway_unique/gradient_checks.jsonl').read_text()
    new_grads = (checks/'A_hard_fixed/gradient_checks.jsonl').read_text()
    if old_grads != new_grads:
        raise AssertionError('Historical/A gradient norms differ')
    for key,value in baseline['config'].items():
        if key in ('experiment','cuda_visible_devices'):
            continue
        if current['config'][key] != value:
            raise AssertionError(f'Historical training config mismatch: {key}')
    result['A_regression'] = dict(passed=True, steps=3, training_images=36, validation_images=13,
                                  exact_model_ema_discriminator_optimizer_rng=True,
                                  exact_gradient_norms=True, same_historical_training_config=True)
    atomic_json(suite/'verification.json',result)
    del baseline,current
    print('A_REGRESSION_PASSED',flush=True)
    jobs = [(name,*launch(name,gpu)) for name,gpu in zip(tuple(EXPERIMENTS)[1:],(1,2,3))]
    for name,process,stream in jobs:
        finish(name,process,stream)

    modes = {}
    for name in EXPERIMENTS:
        folder = checks/name
        state = torch.load(folder/'training_state.pt',map_location='cpu')
        done = json.loads((folder/'completion.json').read_text())
        audit = json.loads((folder/'epoch_audit.jsonl').read_text().splitlines()[-1])
        assert done['smoke_test'] and state['global_step'] == 3
        assert audit['images_seen'] == 36 and audit['discriminator_updates'] == [3]
        assert audit['gradient_checks'][-1]['fab'] > 0 and audit['gradient_checks'][-1]['domain'] > 0
        assert state['optimizer']['state'] and state['critic_optimizers'][0]['state']
        cache = state['latent_domain']
        assert cache['hard'].shape == (12742,) and cache['soft'].shape == (12742,2)
        np.testing.assert_allclose(cache['soft'].sum(1),1,rtol=1e-6)
        assert np.array_equal(cache['hard'],cache['soft'].argmax(1))
        if 'online' in name:
            metrics = json.loads((folder/'domain_cache/refresh_metrics.jsonl').read_text())
            assert metrics['source_images'] == 12742 and sum(metrics['cluster_sizes']) == 12742
            features = np.load(folder/'domain_cache/current_style_features.npy')
            distance = np.stack([np.square(features-center).sum(1) for center in cache['centers']],1)
            np.testing.assert_allclose(cache['soft'],membership(distance,cache['temperature']),rtol=1e-6,atol=1e-7)
        modes[name] = dict(passed=True,steps=3,full_source_refresh='online' in name,
                           fab_and_domain_gradients=True,cache_checkpoint=True,
                           temperature=cache['temperature'])
        del state

    feature = torch.tensor([[.3,.5],[.6,-.2]],requires_grad=True)
    target = torch.tensor([[.8,.2],[.4,.6]],requires_grad=True)
    head = torch.nn.Linear(2,2,bias=False)
    loss,_ = soft_domain_loss(head,feature,target,.7)
    loss.backward()
    assert target.grad is None and feature.grad.abs().sum() > 0 and head.weight.grad.abs().sum() > 0
    from new_experiments.kway_domain.evaluation import verify_standard_confidence
    verify_standard_confidence()
    historical_config = json.loads((project/'stage2-k-way/kway_comparison_100ep_seed11_20261015/04_latent_kway_unique/testing/evaluation_config.json').read_text())
    stage1_config = json.loads((project/'stage1-latent-domain/test_comparison_standard_conf_20261006_201514/latent_unique/evaluation_config.json').read_text())
    for key in ('confidence_mode','confidence','nms_iou','score_threshold','input_shape','letterbox','tta','classes','test_list_sha256','coordinates'):
        assert historical_config[key] == stage1_config[key], key
    result.update(passed=True,modes=modes,soft_target_detached=True,
                  stage1_stage2_standard_evaluation_matches=True)
    atomic_json(suite/'verification.json',result)
    print('ALL_CHECKS_PASSED',json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
