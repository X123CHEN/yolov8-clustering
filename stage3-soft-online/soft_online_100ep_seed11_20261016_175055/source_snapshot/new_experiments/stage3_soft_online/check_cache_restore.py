"""Check restored image-indexed targets and unchanged training RNG after refresh."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from utils.comparison_training import atomic_json, prepare_data
from new_experiments.stage3_soft_online.latent_domain import EXPERIMENTS, DomainTargetCache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',type=Path,required=True)
    suite = parser.parse_args().suite.resolve()
    verification = json.loads((suite/'verification.json').read_text())
    if not verification['passed']:
        raise RuntimeError('Execution checks must finish first')
    checks = suite/'checks'
    first = json.loads((checks/'A_hard_fixed/gradient_checks.jsonl').read_text().splitlines()[0])
    for name in EXPERIMENTS:
        actual = json.loads((checks/name/'gradient_checks.jsonl').read_text().splitlines()[0])
        for key in ('detection','fab'):
            if actual[key] != first[key]:
                raise AssertionError(f'{name} changed the first training batch or task gradients: {key}')
    project = json.loads((suite/'run_manifest.json').read_text())['project']
    _,_,_,_,records,owners,_,_ = prepare_data('latent_unique')
    cache = DomainTargetCache(project,sorted(records),owners,checks/'cache_restore','soft','online')
    state = torch.load(checks/'D_soft_online/training_state.pt',map_location='cpu')['latent_domain']
    cache.load_state_dict(state)
    for key in ('centers','hard','soft'):
        np.testing.assert_array_equal(getattr(cache,key),state[key])
    indices = torch.tensor([12741,0,814,42])
    soft,hard = cache.batch(indices,'cpu')
    np.testing.assert_array_equal(soft.numpy(),state['soft'][indices.numpy()])
    np.testing.assert_array_equal(hard.numpy(),state['hard'][indices.numpy()])
    assert cache.temperature == state['temperature']
    assert cache.last_refresh_epoch == state['last_refresh_epoch']
    verification.update(cache_restore_passed=True,refresh_preserves_first_batch_and_task_gradients=True)
    atomic_json(suite/'verification.json',verification)
    print('CACHE_RESTORE_AND_REFRESH_RNG_CHECK_PASSED',flush=True)


if __name__ == '__main__':
    main()
