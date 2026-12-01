"""Measure clipped parameter contributions against source-validation EMA gradients."""
import argparse
import csv
import gc
import math
import os
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from common import ROOT, PROJECT, read, write, csv_write


def flatten(grads, params):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).detach().reshape(-1)
                      for g, p in zip(grads, params)])


def clipped(grads, params, limit):
    for p, g in zip(params, grads):
        p.grad = None if g is None else g.detach().clone()
    norm = float(torch.nn.utils.clip_grad_norm_(params, limit, error_if_nonfinite=True))
    result = flatten([p.grad for p in params], params)
    for p in params:
        p.grad = None
    return result, norm


def stats(a, ref):
    an, rn = float(a.norm()), float(ref.norm())
    dot = float(torch.dot(a.double(), ref.double()))
    return dict(norm=an, reference_norm=rn, dot=dot,
                cosine=dot/(an*rn) if an and rn else None)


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
    import utils.comparison_training as comparison
    from utils.dataloader import YoloDataset_eval, yolo_dataset_collate_eval
    from new_experiments.component_ablation.latent_domain import (
        IndexedDomainDataset, indexed_domain_collate, soft_domain_loss)
    from new_experiments.component_ablation.discriminator import KWayDiscriminator, dann_coefficient
    state = torch.load(cfg['cases'][case]['checkpoint'], map_location='cpu')
    _, records, owners = comparison.read_records(state['config']['train_txt'], 2)
    _, validation, _ = comparison.read_records(state['config']['val_txt'], 1)
    assert not records.keys() & validation.keys()
    source_rows = [[key] for key in sorted(records)]
    val_lines = [validation[key] for key in sorted(validation)]
    paths = read(cfg['image_index'])
    assert sorted(records) == paths and len(val_lines) == cfg['source_validation_images']
    assert state['epoch'] == cfg['epoch'] and not state['config']['conditional_enabled']
    groups = state['optimizer']['param_groups']
    assert len({g['lr'] for g in groups}) == 1
    assert all(g['momentum'] == .937 and g['nesterov'] and g['dampening'] == 0
               and not g['maximize'] for g in groups)
    ema = YoloBody([640, 640], 4, 's', pretrained=False).cuda().eval()
    ema.load_state_dict(state['ema'], strict=True)
    named = [(n, p) for n, p in ema.named_parameters() if p.requires_grad]
    names, params = zip(*named)
    offsets, pos = [], 0
    for name, param in named:
        offsets.append(dict(name=name, shape=list(param.shape), start=pos, end=pos+param.numel()))
        pos += param.numel()
    reference = torch.zeros(pos, device='cuda')
    val_dataset = YoloDataset_eval(val_lines, [640, 640], 4, epoch_length=100,
                                 mosaic=False, mixup=False, mosaic_prob=0,
                                 mixup_prob=0, train=False, special_aug_ratio=0)

    class Validation(Dataset):
        def __len__(self):
            return len(val_dataset)

        def __getitem__(self, i):
            np.random.seed(11+i)
            random.seed(11+i)
            return val_dataset[i]

    loader = DataLoader(Validation(), batch_size=12, shuffle=False, num_workers=2,
                        collate_fn=yolo_dataset_collate_eval,
                        generator=torch.Generator().manual_seed(11))
    loss_fn = Loss(ema)
    val_total, val_count = 0., 0
    paired_rows = []
    cached = all((out/name).exists() for name in ['validation_ema_gradient.npy',
                 'validation_reference.json', 'parameter_mapping.json', 'validation_paired_loss_audit.csv'])
    if cached:
        saved = read(out/'validation_reference.json')
        assert saved['same_forward_grad_no_grad_max_difference'] < 1e-5
        assert read(out/'parameter_mapping.json') == offsets
        reference.copy_(torch.from_numpy(np.load(out/'validation_ema_gradient.npy')).cuda())
        val_count, val_total = saved['images'], saved['loss']*saved['images']
        for row in csv.DictReader((out/'validation_paired_loss_audit.csv').open()):
            paired_rows.append({k: (int(v) if k in ['batch', 'images'] else float(v) if v else None)
                                for k, v in row.items()})
        print('REUSED_VALIDATION_REFERENCE', case, val_count, flush=True)
    for batch, (images, targets) in enumerate([] if cached else loader):
        images, targets = images.cuda(), targets.cuda()
        outputs = ema(images)
        loss = loss_fn(outputs[:5], targets)
        with torch.no_grad():
            paired_loss = float(loss_fn(outputs[:5], targets))
            reversed_targets = torch.cat([targets[targets[:, 0] == i].flip(0)
                                         for i in range(len(images))])
            reversed_loss = float(loss_fn(outputs[:5], reversed_targets))
            fresh_loss = float(loss_fn(ema(images)[:5], targets)) if batch == 0 else None
        paired_rows.append(dict(batch=batch, images=len(images), grad_loss=float(loss.detach()),
                                same_forward_no_grad_loss=paired_loss,
                                reversed_GT_same_forward_loss=reversed_loss,
                                fresh_no_grad_loss=fresh_loss))
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        reference.add_(flatten(grads, params), alpha=len(images)/len(val_dataset))
        val_total += float(loss.detach())*len(images)
        val_count += len(images)
        del outputs, loss, grads
        if batch % 32 == 0:
            print('VALIDATION_GRADIENT', case, batch, val_count, flush=True)
    actual_loss = val_total/val_count
    historical = next(float(r['val_loss']) for r in csv.DictReader(
        open(cfg['cases'][case]['metrics'])) if int(r['epoch']) == cfg['epoch'])
    max_paired_error = max(abs(r['grad_loss']-r['same_forward_no_grad_loss']) for r in paired_rows)
    reverse_mean = sum(r['reversed_GT_same_forward_loss']*r['images'] for r in paired_rows)/val_count
    csv_write(out/'validation_paired_loss_audit.csv', paired_rows)
    np.save(out/'validation_ema_gradient.npy', reference.cpu().numpy())
    write(out/'parameter_mapping.json', offsets)
    write(out/'validation_reference.json', dict(images=val_count, loss=actual_loss,
          historical_loss=historical, difference=actual_loss-historical,
          same_forward_grad_no_grad_max_difference=max_paired_error,
          reversed_GT_mean_loss=reverse_mean, reversed_GT_mean_difference=reverse_mean-actual_loss,
          GT_order_sensitive_batches=sum(abs(r['reversed_GT_same_forward_loss']-r['grad_loss'])>1e-6 for r in paired_rows),
          first_batch_fresh_no_grad_difference=paired_rows[0]['fresh_no_grad_loss']-paired_rows[0]['grad_loss'],
          mode='detection EMA eval; gradients measured, never applied',
          deterministic_box_order_seed='11+source validation row; no historical loader replay',
          historical_loss_check='descriptive difference; historical validation GT order RNG not replayed'))
    assert max_paired_error < 1e-5, max_paired_error
    del loss_fn, named, params, ema
    gc.collect()
    torch.cuda.empty_cache()

    model = YoloBody([640, 640], 4, 's', pretrained=False).cuda().train()
    model.load_state_dict(state['model'], strict=True)
    head = KWayDiscriminator(2, input_channels=512).cuda().train().requires_grad_(False)
    head.load_state_dict(state['discriminators'][0], strict=True)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert tuple(n for n, _ in named) == names
    assert [list(p.shape) for _, p in named] == [o['shape'] for o in offsets]
    params = [p for _, p in named]
    coeff = dann_coefficient(state['global_step'], state['config']['epochs']*state['config']['steps_per_epoch'])
    weights = {k: state['config'][k] for k in ['detection_weight', 'triplet_weight', 'adversarial_weight']}
    targets_q = np.asarray(state['latent_domain']['soft'], dtype=np.float32).copy()
    ids = read(cfg['cohort'])['sampled_image_indices']
    assert len(ids) == 96
    dataset = IndexedDomainDataset(source_rows, records, owners, 4, 100)
    dataset.base.epoch_now = 28

    class TrainImages(Dataset):
        def __len__(self):
            return len(ids)

        def __getitem__(self, row):
            i = ids[row]
            np.random.seed(11+i)
            random.seed(11+i)
            return dataset[i]

    loader = DataLoader(TrainImages(), batch_size=12, shuffle=False, num_workers=2,
                        collate_fn=indexed_domain_collate,
                        generator=torch.Generator().manual_seed(11))
    mask = torch.cat([torch.full((p.numel(),), n.startswith('backbone.'),
                     device='cuda', dtype=torch.bool) for n, p in named])
    blocks = dict(all=slice(None), backbone=mask, neck_head=~mask)
    loss_fn = Loss(model)
    rows, batches = [], []
    for batch, (images, targets, domains, indices) in enumerate(loader):
        assert indices.tolist() == ids[batch*12:batch*12+len(images)]
        images, targets, domains = images.cuda(), targets.cuda(), domains.cuda()
        buffers = [{k: v.clone() for k, v in module.named_buffers()} for module in [model, head]]
        outputs = model(images)
        detection = loss_fn(outputs[:5], targets)
        triplet = comparison.domain_triplet(outputs, targets, domains, 2)[0]
        q = torch.from_numpy(targets_q[indices.numpy()]).cuda().detach()
        domain_ce = soft_domain_loss(head, outputs[5], q, coeff)[0]
        base = weights['detection_weight']*detection + weights['triplet_weight']*triplet
        adversarial = weights['adversarial_weight']*domain_ce
        g0 = torch.autograd.grad(base, params, retain_graph=True, allow_unused=True)
        ga = torch.autograd.grad(adversarial, params, retain_graph=True, allow_unused=True)
        g1 = [a if b is None else b if a is None else a+b for a, b in zip(g0, ga)]
        assert all((a is None) == (b is None) for a, b in zip(g0, g1))
        if batch == 0:
            direct = torch.autograd.grad(base+adversarial, params, retain_graph=True, allow_unused=True)
            error = float((flatten(direct, params)-flatten(g1, params)).norm())
            relative = error/max(float(flatten(direct, params).norm()), 1e-12)
            assert relative < 1e-5, relative
            write(out/'gradient_decomposition.json', dict(relative_error=relative,
                  support_identical=True, direct_total_loss_gradient_checked=True))
            del direct
        a_flat = flatten(ga, params)
        c0, norm0 = clipped(g0, params, cfg['gradient_clip'])
        c1, norm1 = clipped(g1, params, cfg['gradient_clip'])
        delta = c1-c0
        for block, selection in blocks.items():
            r = dict(case=case, epoch=28, batch=batch, block=block, images=len(images),
                     preclip_base_norm=norm0, preclip_total_norm=norm1,
                     clip_coefficient_base=min(1., 2/(norm0+1e-6)),
                     clip_coefficient_total=min(1., 2/(norm1+1e-6)),
                     detection_loss=float(detection.detach()), domain_ce=float(domain_ce.detach()))
            for prefix, vector in [('raw_domain', a_flat), ('clipped_marginal', delta),
                                   ('clipped_base', c0), ('clipped_total', c1)]:
                r.update({prefix+'_'+k: v for k, v in stats(vector[selection], reference[selection]).items()})
            rows.append(r)
        with torch.no_grad():
            for module, saved in zip([model, head], buffers):
                for k, v in module.named_buffers():
                    v.copy_(saved[k])
        batches.append(dict(batch=batch, image_indices=indices.tolist(), rois=len(targets)))
        csv_write(out/'parameter_feedback.csv', rows)
        print('PARAMETER_FEEDBACK_BATCH', case, batch, flush=True)
        del outputs, detection, triplet, domain_ce, base, adversarial, g0, ga, g1, a_flat, c0, c1, delta, buffers
    write(out/'source_batches.json', batches)
    write(out/'completion.json', dict(complete=True, case=case, epoch=28, source_only=True,
          validation_images=val_count, training_probe_images=96, training_probe_batches=8,
          optimizer_updates=0, formal_weights_modified=False, unseen_used=False,
          coefficient=coeff, weights=weights, saved_optimizer_groups=[{k:v for k,v in g.items() if k!='params'} for g in groups],
          ema_updates=state['ema_updates'], next_ema_decay=.9999*(1-math.exp(-(state['ema_updates']+1)/2000)),
          BN_mode='EMA eval; Student/head train with buffer restoration per batch',
          torch=torch.__version__, numpy=np.__version__, gpu=os.environ['CUDA_VISIBLE_DEVICES']))


if __name__ == '__main__':
    main()
