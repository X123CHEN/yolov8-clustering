"""Check the final fixed coefficient in actual updates before the full run."""
import json

import numpy as np
import torch

from common import ROOT, experiments, read, write


def main():
    suite=ROOT/'model_validation'
    folder=suite/'checks/final_weight/C01_online_class_conditional'
    calibration=read(suite/'weight_calibration.json')
    assert 'train mode' in calibration['mode'] and not calibration['unseen_used']
    assert calibration['conditional_weight']>0
    cfg=read(folder/'run_config.json')
    assert cfg['conditional_adversarial_weight']==calibration['conditional_weight']
    original=torch.load(suite/'checks/reference/M04_student25_r100_fixedT/initial_student.pt',map_location='cpu')
    candidate=torch.load(folder/'initial_student.pt',map_location='cpu')
    assert all(torch.equal(original[k],candidate[k]) for k in original)
    with np.load(folder/'domain_cache/epoch_000.npz') as c, np.load(experiments()['M04']/'domain_cache/epoch_000.npz') as b:
        for key in ['centers','distances','hard','soft']:assert np.array_equal(c[key],b[key]),key
    state=torch.load(folder/'training_state.pt',map_location='cpu')
    assert state['global_step']==3
    assert len(state['conditional_optimizer']['state'])>0
    assert all(torch.isfinite(v).all() for v in state['model'].values())
    audit=json.loads((folder/'epoch_audit.jsonl').read_text().splitlines()[0])
    assert audit['conditional_loss']>0 and audit['conditional_rois']>0
    assert all(np.isfinite(g['conditional']) for g in audit['gradient_checks'])
    assert any(g['conditional']>0 for g in audit['gradient_checks'])
    source=read(suite/'implementation_verification.json')
    assert source['passed']
    source.pop('conditional_weight',None)
    source.update(final_fixed_weight=calibration['conditional_weight'],train_mode_calibration=True,
        final_weight_update_check=True,initial_student_and_targets_match_M04=True)
    write(suite/'implementation_verification.json',source)
    write(suite/'startup_verification.json',dict(passed=True,weight=calibration['conditional_weight'],
        initial_student_exact=True,initial_targets_exact=True,nonzero_conditional_gradients=True,
        finite_updates=True,optimizer_steps=3,formal_epochs=100,formal_seed=11))
    print('STARTUP_VERIFIED',calibration['conditional_weight'])


if __name__=='__main__':main()
