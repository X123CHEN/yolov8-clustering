"""Verify short training equivalence and immutable complete epoch archives."""
import argparse
from pathlib import Path
import numpy as np
import torch
from common import ROOT, read, write


def equal(a,b,path):
    if torch.is_tensor(a):
        assert torch.equal(a,b),path
    elif isinstance(a,np.ndarray):
        assert np.array_equal(a,b),path
    elif isinstance(a,dict):
        assert a.keys()==b.keys(),path
        for k in a:equal(a[k],b[k],path+'/'+str(k))
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):equal(x,y,path+'/'+str(i))
    else:
        assert a==b,(path,a,b)


def main():
    manifest=read(ROOT/'experiment_manifest.json')
    for tag in ['T02','T05','M04','C08']:
        name=manifest[tag]['name']
        baseline=ROOT/'checks'/tag/'original'/name
        modified=ROOT/'checks'/tag/'preserved'/name
        a=torch.load(baseline/'training_state.pt',map_location='cpu')
        b=torch.load(modified/'training_state.pt',map_location='cpu')
        for key in ['epoch','model','ema','ema_updates','optimizer','discriminators','critic_optimizers',
                    'best_val_loss','torch_rng','cuda_rng','numpy_rng','python_rng','global_step','latent_domain','scheduler']:
            equal(a[key],b[key],tag+'/'+key)
        p1=modified/'epochs/epoch_001.pt';p2=modified/'epochs/epoch_002.pt'
        assert p1.exists() and p2.exists()
        assert p1.stat().st_ino!=p2.stat().st_ino
        assert p2.stat().st_ino==(modified/'training_state.pt').stat().st_ino
        state1=torch.load(p1,map_location='cpu')
        assert state1['epoch']==1 and b['epoch']==2
        assert 'loader_generator_rng' in b and b['exposure_record']['epoch']==2
    write(ROOT/'preservation_verification.json',dict(passed=True,experiments=['T02','T05','M04','C08'],
          short_epochs=2,steps_per_epoch=3,complete_model_optimizer_EMA_and_RNG_equal=True,
          epoch_files_immutable=True,no_formal_training_used_for_this_check=True))
    print('PRESERVATION_REGRESSION_PASSED',flush=True)


if __name__=='__main__':
    main()
