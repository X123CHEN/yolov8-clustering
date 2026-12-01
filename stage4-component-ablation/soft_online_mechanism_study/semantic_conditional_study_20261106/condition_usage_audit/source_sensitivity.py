"""Paired source-only class-input sensitivity of the saved Student/ROI head."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, CLASSES, read, write, csv_write, metadata
from extract_roi import SourceImages

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset


def gradient_comparison(current, reference):
    a, b = current.flatten(), reference.flatten()
    na, nb = float(a.norm()), float(b.norm())
    return dict(gradient_norm=na, reference_gradient_norm=nb,
                gradient_norm_ratio=na / nb if nb else None,
                gradient_cosine=float(torch.dot(a, b) / (na * nb)) if na and nb else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--smoke-check', action='store_true')
    args = parser.parse_args()
    suite = ROOT / 'model_validation'
    folder = suite / 'C01_online_class_conditional'
    checkpoint = args.checkpoint or folder / 'best_training_state.pt'
    output = args.output or ROOT / 'condition_usage_audit/selected_best'
    assert not (output / 'completion.json').exists(), 'Keep completed diagnostics; use another output directory.'
    assert int(os.environ['CUDA_VISIBLE_DEVICES']) in read(ROOT / 'autonomous_execution_policy.json')['allowed_gpus']
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    if args.smoke_check:
        assert 'checks' in output.parts and 'checks' in checkpoint.parts
    else:
        done = read(folder / 'completion.json')
        assert done['epochs_completed'] == 100 and not done['smoke_test']
        assert checkpoint.resolve() == (folder / 'best_training_state.pt').resolve()
    torch.set_num_threads(2)
    torch.manual_seed(11)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    snapshot = suite / 'source_snapshot'
    sys.path.insert(0, str(snapshot))
    from nets.yolo import YoloBody
    from utils.comparison_training import pooled_objects
    from new_experiments.component_ablation.class_conditional import ConditionalROIDiscriminator, conditional_roi_loss
    from new_experiments.component_ablation.discriminator import GradientReverse

    state = torch.load(checkpoint, map_location='cpu')
    epoch = state['epoch']
    if not args.smoke_check:
        assert epoch == read(folder / 'best_checkpoint.json')['epoch']
    model = YoloBody([640, 640], 4, 's', pretrained=False).cuda().eval()
    model.load_state_dict(state['model'], strict=True)
    head = ConditionalROIDiscriminator().cuda().eval()
    head.load_state_dict(state['conditional_head'], strict=True)
    for parameter in list(model.parameters()) + list(head.parameters()):
        parameter.requires_grad_(False)
    soft = np.asarray(state['latent_domain']['soft']).copy()
    refresh_epoch = state['latent_domain']['last_refresh_epoch']
    weight = state['config']['conditional_adversarial_weight']
    del state
    gc.collect()

    calibration = read(suite / 'weight_calibration.json')
    sampled = calibration['sampled_image_indices']
    paths = read(ROOT / 'image_index.json')
    assert paths == read(checkpoint.parent / 'domain_cache/image_index.json')
    assert [paths[i] for i in sampled] == calibration['sampled_paths']
    assert len(paths) == len(soft) == 12742 and len(sampled) == 96
    loader = DataLoader(Subset(SourceImages(paths), sampled), batch_size=12, shuffle=False,
                        num_workers=2, generator=torch.Generator().manual_seed(11))
    meta = metadata()
    rows, roi_rows = [], []
    for step, (images, indices, widths, heights) in enumerate(loader):
        targets, roi_ids = [], []
        for b, (idx, width, height) in enumerate(zip(indices.tolist(), widths.tolist(), heights.tolist())):
            for box_id, (x1, y1, x2, y2, cls) in enumerate(json.loads(meta[paths[idx]]['boxes_json'])):
                x1, x2 = np.clip([x1, x2], 0, width) / width
                y1, y2 = np.clip([y1, y2], 0, height) / height
                if x2 <= x1 or y2 <= y1:
                    continue
                targets.append([b, cls, (x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1])
                roi_ids.append(dict(image_index=idx, image=paths[idx], box_index=box_id, disease=CLASSES[int(cls)]))
        target = torch.tensor(targets, device='cuda', dtype=torch.float32).reshape(-1, 6)
        assert len(target), 'Record a separate empty-ROI batch if the sample definition changes.'
        with torch.no_grad():
            feature = model.backbone(images.cuda())[2]
        feature = feature.detach().requires_grad_(True)
        embedding = pooled_objects(feature, target)
        owners, classes = target[:, 0].long(), target[:, 1].long()
        counts = torch.bincount(owners, minlength=len(images)).to(feature.dtype)
        q = torch.from_numpy(soft[indices.numpy()]).cuda().detach()[owners]
        onehot = F.one_hot(classes, num_classes=4).to(feature.dtype)
        conditions = [('true', onehot), ('zero', torch.zeros_like(onehot))]
        conditions += [(f'cyclic_{shift}', F.one_hot((classes+shift) % 4, num_classes=4).to(feature.dtype))
                       for shift in [1, 2, 3]]
        reference_probability, reference_gradients = None, {}
        for name, condition in conditions:
            logits = head.net(torch.cat([GradientReverse.apply(embedding, 1.), condition.detach()], 1))
            logp = F.log_softmax(logits, 1)
            probability = logp.exp().detach()
            contributions = -(q * logp).sum(1) / counts[owners] / len(images)
            if name == 'true':
                original, _ = conditional_roi_loss(head, feature, target, torch.from_numpy(soft[indices.numpy()]).cuda(), 1.)
                assert torch.allclose(contributions.sum(), original, atol=1e-7, rtol=1e-6)
                direct_gradient = torch.autograd.grad(original, feature, retain_graph=True)[0]
                reference_probability = probability
            for category in [-1, 0, 1, 2, 3]:
                mask = torch.ones_like(classes, dtype=torch.bool) if category == -1 else classes == category
                if not mask.any():
                    continue
                loss = contributions[mask].sum()
                gradient = torch.autograd.grad(loss, feature, retain_graph=True)[0].detach()
                if name == 'true':
                    reference_gradients[category] = gradient
                    if category == -1:
                        assert torch.allclose(gradient, direct_gradient, atol=1e-8, rtol=1e-5)
                p, r = probability[mask], reference_probability[mask]
                middle = (p+r)/2
                js = .5*((p*(p.clamp_min(1e-12).log()-middle.clamp_min(1e-12).log())).sum(1)
                          +(r*(r.clamp_min(1e-12).log()-middle.clamp_min(1e-12).log())).sum(1))
                rows.append(dict(batch=step, condition=name, disease='all' if category == -1 else CLASSES[category],
                    rois=int(mask.sum()), images=len(images), image_normalized_ce=float(loss),
                    mean_probability_l1=float((p-r).abs().sum(1).mean()), mean_js=float(js.mean()),
                    predicted_domain_flip_rate=float((p.argmax(1)!=r.argmax(1)).float().mean()),
                    **gradient_comparison(gradient, reference_gradients[category])))
            for j, item in enumerate(roi_ids):
                roi_rows.append(dict(batch=step, condition=name, **item, probability_0=float(probability[j, 0]),
                    target_0=float(q[j, 0])))
        assert all(parameter.grad is None for parameter in head.parameters())
        print('SOURCE_CONDITION_BATCH', step, len(target), flush=True)
    csv_write(output / 'paired_gradients.csv', rows)
    csv_write(output / 'roi_probabilities.csv', roi_rows)
    write(output / 'completion.json', dict(complete=True, smoke_check=args.smoke_check, source_only=True,
        checkpoint=str(checkpoint), checkpoint_epoch=epoch, last_refresh_epoch=refresh_epoch,
        model_kind='paired saved Student and auxiliary head; not detection EMA',
        source_snapshot=str(snapshot), seed=11, images=96, batches=8,
        sampled_image_indices=sampled, sampled_paths=calibration['sampled_paths'],
        mode='eval, fixed same-forward features; GRL=1; unweighted CE gradients with respect to feat3',
        formal_conditional_weight=weight, preprocessing='RGB BICUBIC direct640 /255, no augmentation',
        optimizer_updates=0, source_validation_used=False, unseen_used=False,
        original_objective_loss_and_gradient_match=True,
        class_contributions='original per-image ROI counts and batch denominator retained for every class',
        gpu=os.environ['CUDA_VISIBLE_DEVICES'], torch=torch.__version__, numpy=np.__version__))
    print('SOURCE_CONDITION_COMPLETE', output, flush=True)


if __name__ == '__main__':
    main()
