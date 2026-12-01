"""Compare existing q25/q28 targets within fixed parameter and forward states."""
import argparse
import csv
import gc
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from common import ROOT, read, write, csv_write


def flatten(grads, params):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).detach().reshape(-1)
                      for g, p in zip(grads, params)])


def clipped(grads, params):
    for p, g in zip(params, grads):
        p.grad = None if g is None else g.detach().clone()
    norm = float(torch.nn.utils.clip_grad_norm_(params, 2., error_if_nonfinite=True))
    vector = flatten([p.grad for p in params], params)
    for p in params:
        p.grad = None
    return vector, norm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', choices=['C08', 'C10'], required=True)
    case = parser.parse_args().case
    cfg = read(ROOT/'diagnosis_config.json')
    out = ROOT/case
    out.mkdir(exist_ok=True)
    assert not (out/'completion.json').exists()
    assert int(os.environ['CUDA_VISIBLE_DEVICES']) in [0, 1, 4, 5]
    torch.set_num_threads(2)
    torch.manual_seed(11)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    sys.path.insert(0, cfg['source_snapshot'])
    from nets.yolo import YoloBody
    from nets.yolo_training import Loss
    from utils.comparison_training import read_records, domain_triplet
    from new_experiments.component_ablation.latent_domain import IndexedDomainDataset, indexed_domain_collate
    from new_experiments.component_ablation.discriminator import KWayDiscriminator, GradientReverse, dann_coefficient

    states = {c: torch.load(info['checkpoint'], map_location='cpu') for c, info in cfg['cases'].items()}
    q25 = np.asarray(states['C08']['latent_domain']['soft'], dtype=np.float32).copy()
    q28 = np.asarray(states['C10']['latent_domain']['soft'], dtype=np.float32).copy()
    anchor_cache = Path(cfg['cases']['C10']['checkpoint']).parents[1]/'domain_cache/epoch_025.npz'
    assert np.array_equal(q25, np.load(anchor_cache)['soft'])
    versions = dict(q25=q25, q28=q28)
    state = states[case]
    assert state['epoch'] == 28 and not state['config']['conditional_enabled']
    _, records, owners = read_records(state['config']['train_txt'], 2)
    assert sorted(records) == read(cfg['image_index']) and len(q25) == len(q28) == len(records)
    assert state['latent_domain']['last_refresh_epoch'] == 25
    assert (case == 'C08') or state['last_assignment_epoch'] == 28
    write(out/'target_alignment.json', dict(image_count=len(records),
          q25_equals_C10_epoch25_cache=True, center_last_refit_epoch=25,
          q28_is_C10_after_epoch28=True, target_difference_mean_L1=float(np.abs(q28-q25).sum(1).mean()),
          actual_version='q25' if case == 'C08' else 'q28'))
    del states
    gc.collect()

    model = YoloBody([640, 640], 4, 's', pretrained=False).cuda().train()
    model.load_state_dict(state['model'], strict=True)
    head = KWayDiscriminator(2, input_channels=512).cuda().train().requires_grad_(False)
    head.load_state_dict(state['discriminators'][0], strict=True)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    reference_dir = Path(cfg['reference_batch'])/case
    mapping = read(reference_dir/'parameter_mapping.json')
    assert [n for n, _ in named] == [r['name'] for r in mapping]
    assert [list(p.shape) for p in params] == [r['shape'] for r in mapping]
    reference = torch.from_numpy(np.load(reference_dir/'validation_ema_gradient.npy')).cuda()
    assert reference.numel() == sum(p.numel() for p in params) and torch.isfinite(reference).all()
    historical = {(int(r['batch']), r['block']): r for r in csv.DictReader(
        (reference_dir/'parameter_feedback.csv').open())}
    mask = torch.cat([torch.full((p.numel(),), n.startswith('backbone.'), device='cuda', dtype=torch.bool)
                      for n, p in named])
    blocks = dict(all=slice(None), backbone=mask, neck_head=~mask)
    coeff = dann_coefficient(state['global_step'], state['config']['epochs']*state['config']['steps_per_epoch'])
    weights = {k: state['config'][k] for k in ['detection_weight', 'triplet_weight', 'adversarial_weight']}
    ids = read(cfg['cohort'])['sampled_image_indices']
    dataset = IndexedDomainDataset([[p] for p in sorted(records)], records, owners, 4, 100)
    dataset.base.epoch_now = 28

    class Images(Dataset):
        def __len__(self):
            return len(ids)

        def __getitem__(self, row):
            index = ids[row]
            np.random.seed(11+index)
            random.seed(11+index)
            return dataset[index]

    loader = DataLoader(Images(), batch_size=12, shuffle=False, num_workers=2,
                        collate_fn=indexed_domain_collate, generator=torch.Generator().manual_seed(11))
    rows, batches, reproduction_errors = [], [], []
    loss_fn = Loss(model)
    for batch, (images, targets, domains, indices) in enumerate(loader):
        assert indices.tolist() == ids[batch*12:batch*12+len(images)]
        images, targets, domains = images.cuda(), targets.cuda(), domains.cuda()
        buffers = [{k: v.clone() for k, v in module.named_buffers()} for module in [model, head]]
        outputs = model(images)
        detection = loss_fn(outputs[:5], targets)
        fab = domain_triplet(outputs, targets, domains, 2)[0]
        base = weights['detection_weight']*detection + weights['triplet_weight']*fab
        g0 = torch.autograd.grad(base, params, retain_graph=True, allow_unused=True)
        c0, norm0 = clipped(g0, params)
        logp = head(GradientReverse.apply(outputs[5], coeff)).log_softmax(1)
        for version, fullq in versions.items():
            q = torch.from_numpy(fullq[indices.numpy()]).cuda().detach()
            ce = -(q*logp).sum(1).mean()
            ga = torch.autograd.grad(weights['adversarial_weight']*ce, params,
                                     retain_graph=True, allow_unused=True)
            g1 = [a if b is None else b if a is None else a+b for a, b in zip(g0, ga)]
            assert all((a is None) == (b is None) for a, b in zip(g0, g1))
            c1, norm1 = clipped(g1, params)
            marginal = c1-c0
            for block, selection in blocks.items():
                vector, ref = marginal[selection], reference[selection]
                vn, rn = float(vector.norm()), float(ref.norm())
                dot = float(torch.dot(vector.double(), ref.double()))
                row = dict(case=case, batch=batch, block=block, version=version,
                           images=len(images), domain_ce=float(ce.detach()), detection_loss=float(detection.detach()),
                           marginal_dot=dot, marginal_cosine=dot/(vn*rn) if vn and rn else None,
                           marginal_norm=vn, preclip_base_norm=norm0, preclip_total_norm=norm1)
                rows.append(row)
                if version == ('q25' if case == 'C08' else 'q28'):
                    previous = historical[(batch, block)]
                    errors = dict(case=case, batch=batch, block=block,
                                  domain_ce_error=float(ce.detach())-float(previous['domain_ce']),
                                  marginal_dot_error=dot-float(previous['clipped_marginal_dot']),
                                  marginal_norm_error=vn-float(previous['clipped_marginal_norm']))
                    assert abs(errors['domain_ce_error']) < 1e-5, errors
                    assert abs(errors['marginal_dot_error']) < 1e-6, errors
                    assert abs(errors['marginal_norm_error']) < 1e-6, errors
                    reproduction_errors.append(errors)
            del ga, g1, c1, marginal, ce, vector
        with torch.no_grad():
            for module, saved in zip([model, head], buffers):
                for k, v in module.named_buffers():
                    v.copy_(saved[k])
        batches.append(dict(batch=batch, image_indices=indices.tolist(), rois=len(targets)))
        csv_write(out/'parameter_feedback.csv', rows)
        csv_write(out/'actual_target_reproduction.csv', reproduction_errors)
        print('PAIRED_TARGET_PARAMETER_BATCH', case, batch, flush=True)
        del outputs, detection, fab, base, g0, c0, logp, buffers
    write(out/'source_batches.json', batches)
    write(out/'completion.json', dict(complete=True, case=case, epoch=28,
          source_only=True, images=96, batches=8, target_versions=list(versions),
          new_validation_passes=0, new_full_source_feature_extractions=0, optimizer_updates=0,
          reused_validation_reference=str(reference_dir/'validation_ema_gradient.npy'),
          Student_and_head_BN='train; buffers restored each batch; one shared head forward',
          coefficient=coeff, weights=weights, unseen_used=False,
          torch=torch.__version__, numpy=np.__version__, gpu=os.environ['CUDA_VISIBLE_DEVICES']))


if __name__ == '__main__':
    main()
