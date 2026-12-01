"""Compare zero-weight replay and verify the positive refresh/resume smoke."""
import csv

import numpy as np
import torch

from common import ROOT, experiments, read, write


def equal(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def main():
    suite=ROOT/'model_validation'
    reference=suite/'checks/reference/M04_student25_r100_fixedT'
    zero=suite/'checks/zero/check_conditional_zero'
    positive=suite/'checks/positive/C01_online_class_conditional'
    assert read(suite/'objective_verification.json')['passed']
    a=torch.load(reference/'training_state.pt',map_location='cpu')
    b=torch.load(zero/'training_state.pt',map_location='cpu')
    for group in ['model','ema','optimizer','discriminators','critic_optimizers','torch_rng','cuda_rng','numpy_rng','python_rng','latent_domain']:
        assert equal(a[group],b[group]),group
    assert a['global_step']==b['global_step']==3 and a['best_val_loss']==b['best_val_loss']
    reference_source=experiments()['M04'].parent/'source_snapshot'
    source=suite/'source_snapshot'
    for rel in ['nets/yolo.py','nets/yolo_training.py','utils/comparison_training.py',
                'utils/dataloader.py','new_experiments/component_ablation/latent_domain.py',
                'new_experiments/component_ablation/discriminator.py','new_experiments/component_ablation/evaluation.py']:
        assert (source/rel).read_bytes()==(reference_source/rel).read_bytes(),rel
    state=torch.load(positive/'training_state.pt',map_location='cpu')
    assert state['epoch']==2 and state['global_step']==6
    calibration=suite/'checks/initialization_eval/weight_calibration.json'
    if not calibration.exists():calibration=suite/'weight_calibration.json'
    assert state['config']['conditional_adversarial_weight']==read(calibration)['conditional_weight']
    assert len(state['conditional_optimizer']['state'])>0
    assert read(positive/'completion.json')['smoke_test']
    before=torch.load(positive/'refresh_snapshots/epoch_000_before.pt',map_location='cpu')
    after=torch.load(positive/'refresh_snapshots/epoch_000_after.pt',map_location='cpu')
    for group in ['model','ema','conditional_head','optimizer','discriminators','critic_optimizers','conditional_optimizer','torch_rng','cuda_rng','numpy_rng','python_rng']:
        assert equal(before[group],after[group]),group
    assert np.load(positive/'refresh_snapshots/epoch_000_source_features.npy',mmap_mode='r').shape==(12742,256)
    assert (positive/'refresh_snapshots/epoch_001_first_batch_triplets.json').exists()
    triplets=read(positive/'refresh_snapshots/epoch_001_first_batch_triplets.json')
    assert set(triplets['scales'])=={'feat2','feat3'}
    assert any(not torch.equal(after['conditional_head'][k],state['conditional_head'][k]) for k in state['conditional_head'])
    audits=[__import__('json').loads(line) for line in (positive/'epoch_audit.jsonl').read_text().splitlines()]
    assert len(audits)==2 and all(r['conditional_rois']>0 and r['conditional_loss']>0 for r in audits)
    assert all(np.isfinite(g['conditional']) for r in audits for g in r['gradient_checks'])
    write(suite/'implementation_verification.json',dict(passed=True,
        zero_weight_replay='exact equality after 3 steps: Student, EMA, image discriminator, both original optimizers, all RNGs and target cache',
        preserved_source=['detector','FAB/triplet','data','target refresh','image domain objective','evaluation'],
        positive_smoke='3 steps + full-source refresh + resumed next 3 steps',
        before_after_snapshots=True,actual_triplet_audit=True,conditional_optimizer_resumed=True,
        objective_checks=read(suite/'objective_verification.json'),
        positive_smoke_weight=state['config']['conditional_adversarial_weight']))
    print('IMPLEMENTATION_VERIFIED: zero-weight exact replay, positive refresh and resume passed.')


if __name__=='__main__':main()
