"""Periodic full-source soft M-steps with detached, median-scaled targets."""
from copy import deepcopy
import json
import time

import numpy as np
import torch
from torch import nn

from utils.comparison_training import atomic_json
from new_experiments.stage3_soft_online.latent_domain import (
    IndexedDomainDataset, indexed_domain_collate, load_initial, distances,
    membership, extract_style_features, soft_domain_loss)

EXPERIMENTS = {
    'E_original_D': ('soft', 'online'),
    'F_original_D_center_teacher_EMA': ('soft', 'online'),
}
CENTER_DECAY = 0.5
TEACHER_DECAY = 0.999


class StyleTeacher(nn.Module):
    """EMA copy of the shallow backbone; used only by the clustering pass."""
    def __init__(self, student):
        super().__init__()
        self.backbone = nn.Module()
        for name in ('stem', 'dark2', 'dark3'):
            self.backbone.add_module(name, deepcopy(getattr(student.backbone, name)))
        self.requires_grad_(False).eval()
        self.updates = 0

    @torch.no_grad()
    def update(self, student):
        source = student.backbone.state_dict()
        for name, value in self.backbone.state_dict().items():
            current = source[name].detach()
            if value.is_floating_point():
                value.mul_(TEACHER_DECAY).add_(current, alpha=1 - TEACHER_DECAY)
            else:
                value.copy_(current)
        self.updates += 1


def temperature_from(distance):
    temperature = float(np.median(np.abs(distance[:, 0] - distance[:, 1])))
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Source distance margins must define a positive dynamic temperature')
    return temperature


def soft_center_step(features, previous_centers, previous_hard, center_decay):
    before = distances(features, previous_centers)
    temperature_before = temperature_from(before)
    weights = membership(before, temperature_before)
    mass = weights.sum(0)
    if not np.isfinite(mass).all() or np.any(mass <= 0):
        raise ValueError('Soft M-step has no positive finite source mass')
    proposed = (weights.T @ features) / mass[:, None]
    centers = center_decay * previous_centers + (1 - center_decay) * proposed
    distance = distances(features, centers)
    hard = distance.argmin(1)
    swap = np.count_nonzero(1 - hard != previous_hard) < np.count_nonzero(hard != previous_hard)
    if swap:
        centers = centers[::-1].copy()
        distance = distance[:, ::-1].copy()
        hard = 1 - hard
    temperature = temperature_from(distance)
    soft = membership(distance, temperature).astype(np.float32)
    if not np.isfinite(centers).all() or not np.isfinite(soft).all():
        raise ValueError('Nonfinite soft centers or domain targets')
    return dict(centers=centers, distances=distance, hard=hard, soft=soft,
                temperature=temperature, temperature_before=temperature_before,
                proposed_centers=proposed, soft_mass=mass, swapped=bool(swap))


class DomainTargetCache:
    def __init__(self, project, paths, owners, folder, experiment):
        self.project, self.paths, self.folder = project, list(paths), folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.center_decay = CENTER_DECAY if experiment.startswith('F_') else 0.
        features, self.mean, self.scale, self.centers, _ = load_initial(project, paths, owners)
        distance = distances(features, self.centers)
        self.temperature = temperature_from(distance)
        self.hard = distance.argmin(1)
        self.soft = membership(distance, self.temperature).astype(np.float32)
        self.last_refresh_epoch = 0
        self.total_refresh_time_s = 0.
        atomic_json(self.folder / 'image_index.json', self.paths)
        self.save_cache(0, distance)

    def batch(self, indices, device):
        indices = indices.cpu().numpy()
        return (torch.from_numpy(self.soft[indices]).to(device),
                torch.from_numpy(self.hard[indices]).to(device))

    def state_dict(self):
        return {key: getattr(self, key) for key in (
            'centers', 'temperature', 'hard', 'soft', 'last_refresh_epoch',
            'total_refresh_time_s', 'center_decay')}

    def load_state_dict(self, state):
        if state['center_decay'] != self.center_decay:
            raise ValueError('Resume center EMA decay differs')
        for key, value in state.items():
            setattr(self, key, value)

    def save_cache(self, epoch, distance, **extra):
        np.savez_compressed(self.folder / f'epoch_{epoch:03d}.npz',
                            centers=self.centers, hard=self.hard, soft=self.soft,
                            distances=distance, temperature=self.temperature, **extra)

    def refresh(self, encoder, completed_epochs, batch_size, workers):
        started = time.perf_counter()
        raw = extract_style_features(encoder, self.paths, batch_size, workers)
        features = (raw.astype(np.float64) - self.mean) / self.scale
        np.save(self.folder / 'current_style_features.npy', features)
        previous_centers, previous_soft, previous_hard = self.centers, self.soft, self.hard
        result = soft_center_step(features, previous_centers, previous_hard, self.center_decay)
        for key in ('centers', 'temperature', 'hard', 'soft'):
            setattr(self, key, result[key])
        self.last_refresh_epoch = completed_epochs
        self.save_cache(completed_epochs, result['distances'], previous_centers=previous_centers,
                        proposed_centers=result['proposed_centers'], soft_mass=result['soft_mass'],
                        temperature_before=result['temperature_before'], swapped=result['swapped'])
        elapsed = time.perf_counter() - started
        self.total_refresh_time_s += elapsed
        metrics = dict(completed_epochs=completed_epochs, next_training_epoch=completed_epochs + 1,
                       source_images=len(features), soft_m_steps=1, center_ema_decay=self.center_decay,
                       encoder='ema_teacher' if isinstance(encoder, StyleTeacher) else 'current_student',
                       teacher_updates=encoder.updates if isinstance(encoder, StyleTeacher) else None,
                       cluster_sizes=np.bincount(self.hard, minlength=2).tolist(),
                       soft_mass=result['soft_mass'].tolist(),
                       temperature_before=result['temperature_before'], temperature=self.temperature,
                       mean_entropy=float(-(self.soft * np.log(np.maximum(self.soft, 1e-30))).sum(1).mean()),
                       mean_pmax=float(self.soft.max(1).mean()),
                       center_separation=float(np.linalg.norm(self.centers[0] - self.centers[1])),
                       center_movement=np.linalg.norm(self.centers - previous_centers, axis=1).tolist(),
                       hard_assignment_change_rate=float(np.mean(self.hard != previous_hard)),
                       soft_assignment_drift=float(np.abs(self.soft - previous_soft).sum(1).mean()),
                       swapped=result['swapped'], refresh_time_s=elapsed)
        with (self.folder / 'refresh_metrics.jsonl').open('a') as stream:
            stream.write(json.dumps(metrics) + '\n')
        print('ONLINE_REFRESH ' + json.dumps(metrics), flush=True)
        return metrics
