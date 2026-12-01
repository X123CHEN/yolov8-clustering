"""Extract source background styles from a Student with cross-epoch backbone BN buffers."""
import argparse,gc,os,sys
from pathlib import Path
import numpy as np
import torch
from common import ROOT,PROJECT,read,write


def main():
    cfg=read(ROOT/'diagnosis_config.json');parser=argparse.ArgumentParser();parser.add_argument('--case',choices=cfg['cross_cases'],required=True);name=parser.parse_args().case;case=cfg['cross_cases'][name];out=ROOT/name;assert not (out/'completion.json').exists();out.mkdir(exist_ok=True)
    assert int(os.environ['CUDA_VISIBLE_DEVICES']) in [0,1,4,5]
    torch.set_num_threads(2);torch.manual_seed(11);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    sys.path.insert(0,cfg['source_snapshot'])
    from nets.yolo import YoloBody
    from new_experiments.component_ablation.background_domain import extract_background_style_features
    from new_experiments.component_ablation.latent_domain import distances,membership
    w_path=cfg['checkpoints'][str(case['weights_epoch'])];b_path=cfg['checkpoints'][str(case['buffers_epoch'])]
    a=torch.load(w_path,map_location='cpu');b=torch.load(b_path,map_location='cpu');assert a['epoch']==case['weights_epoch'] and b['epoch']==case['buffers_epoch']
    weights=a['model'];buffers=b['model'];model=YoloBody([640,640],4,'s',pretrained=False).cuda().eval().requires_grad_(False)
    names=[k for k,_ in model.named_buffers() if k.startswith('backbone.') and k.endswith(('running_mean','running_var','num_batches_tracked'))];assert names
    mixed={k:(buffers[k] if k in names else value) for k,value in weights.items()};model.load_state_dict(mixed,strict=True)
    assert all(torch.equal(v.detach().cpu(),weights[k]) for k,v in model.named_parameters())
    assert all(torch.equal(v.detach().cpu(),buffers[k] if k in names else weights[k]) for k,v in model.named_buffers())
    write(out/'mixed_state_verification.json',dict(passed=True,all_parameters_from_weight_epoch=True,BN_affine_from_weight_epoch=True,only_backbone_BN_running_buffers_swapped=True,swapped_buffers=names,weights_checkpoint=w_path,buffers_checkpoint=b_path))
    del a,b,weights,buffers,mixed;gc.collect()
    paths=read(cfg['image_index']);raw,counts=extract_background_style_features(model,paths,12,8,PROJECT)
    run=Path(cfg['source_run'])
    with np.load(run/'refresh_snapshots/fixed_scaler.npz') as c:mean=c['mean'].copy();scale=c['scale'].copy()
    with np.load(cfg['actual_targets']['26']) as a,np.load(cfg['actual_targets']['27']) as b:
        assert np.array_equal(a['centers'],b['centers']) and float(a['temperature'])==float(b['temperature']);centers=a['centers'].copy();temperature=float(a['temperature']);assert np.array_equal(counts,a['background_cells']) and np.array_equal(counts,b['background_cells'])
    features=(raw.astype(np.float64)-mean)/scale;d=distances(features,centers);q=membership(d,temperature).astype(np.float32)
    np.save(out/'normalized_source_features.npy',features);np.savez_compressed(out/'diagnostic_targets.npz',soft=q,hard=q.argmax(1),distances=d,centers=centers,temperature=temperature,background_cells=counts)
    write(out/'completion.json',dict(complete=True,case=name,weights_epoch=case['weights_epoch'],buffers_epoch=case['buffers_epoch'],images=len(paths),source_snapshot=cfg['source_snapshot'],weights_checkpoint=w_path,buffers_checkpoint=b_path,only_backbone_running_buffers_changed=True,source_only=True,optimizer_updates=0,formal_weights_or_targets_changed=False,S0_T0_centers_preserved=True,background_cells_match_actual=True,gpu=os.environ['CUDA_VISIBLE_DEVICES'],torch=torch.__version__,numpy=np.__version__,seed=11))
    print('CROSS_BN_SOURCE_COMPLETE',name,flush=True)


if __name__=='__main__':main()
