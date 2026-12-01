"""Detached image-indexed targets with a fixed scaler and periodic re-clustering."""
from contextlib import contextmanager
import csv
import json
from pathlib import Path
import random
import subprocess
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from utils.comparison_training import DomainDataset, domain_collate, atomic_json
from new_experiments.component_ablation.discriminator import GradientReverse

class IndexedDomainDataset(DomainDataset):
    def __getitem__(self, index):
        samples = super().__getitem__(index)
        return [(sample, item) for sample, item in zip(samples, self.rows[index])]


def indexed_domain_collate(batch):
    images, targets, domains = domain_collate([[sample for sample, _ in row] for row in batch])
    indices = torch.tensor([item for row in batch for _, item in row], dtype=torch.long)
    return images, targets, domains, indices


def distances(features, centers):
    return np.stack([np.square(features - center).sum(1) for center in centers], axis=1)


def membership(distance, temperature):
    logits = -distance / temperature
    logits -= logits.max(1, keepdims=True)
    weights = np.exp(logits)
    return weights / weights.sum(1, keepdims=True)


def update_soft_targets(previous, current, rate):
    if rate == 1.0:
        return current
    return ((1.0 - rate) * previous + rate * current).astype(np.float32)


def soft_domain_loss(discriminator, features, targets, coefficient):
    logits = discriminator(GradientReverse.apply(features, coefficient))
    return -(targets.detach() * F.log_softmax(logits, dim=1)).sum(1).mean(), logits


def load_initial(project, paths, owners, temperature_multiplier=0.5):
    root = Path(project) / 'stage0-latent_domain_analysis'
    with (root / 'features/metadata.csv').open() as stream:
        metadata = list(csv.DictReader(stream))
    index = {str(Path(row['image_path']).resolve()): i for i, row in enumerate(metadata)}
    if set(index) != set(paths):
        raise ValueError('Stage-zero features must cover exactly the Unique source training set')
    raw = np.load(root / 'features/style_features.npy', allow_pickle=False)
    mean = np.load(root / 'results/scaler_mean.npy', allow_pickle=False)
    scale = np.load(root / 'results/scaler_scale.npy', allow_pickle=False)
    centers = np.load(root / 'results/cluster_centers.npy', allow_pickle=False)
    features = (raw[[index[path] for path in paths]].astype(np.float64) - mean) / scale
    hard = distances(features, centers).argmin(1)
    expected = np.array([owners[path] for path in paths], dtype=np.int64)
    if not np.array_equal(hard, expected):
        raise ValueError('Initial centers/feature mapping disagree with historical hard targets')
    temperature = temperature_multiplier * np.median(np.abs(np.diff(distances(features, centers), axis=1)))
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Source median distance margin must define a positive temperature')
    return features, mean, scale, centers, float(temperature)


class StyleImages(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = image.convert('RGB').resize((640, 640), Image.Resampling.BICUBIC)
            array = np.asarray(image, dtype=np.float32) / np.float32(255.)
        return torch.from_numpy(array.transpose(2, 0, 1).copy())


@contextmanager
def isolated_random_state():
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def extract_style_features(student, paths, batch_size, workers):
    generator = torch.Generator().manual_seed(0)
    loader = DataLoader(StyleImages(paths), batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=True, generator=generator)
    modes = [(module, module.training) for module in student.modules()]
    chunks = []
    try:
        student.eval()
        with isolated_random_state(), torch.inference_mode():
            for step, images in enumerate(loader):
                images = images.cuda(non_blocking=True)
                backbone = student.backbone
                feature = backbone.dark3(backbone.dark2(backbone.stem(images)))
                if tuple(feature.shape[1:]) != (128, 80, 80):
                    raise ValueError(f'Unexpected feat1 shape: {feature.shape}')
                vector = torch.cat((feature.mean((2, 3)), feature.std((2, 3), correction=1)), 1)
                chunks.append(vector.cpu().numpy())
                if step % 100 == 0:
                    print(f'STYLE_FEATURES {min((step+1)*batch_size, len(paths))}/{len(paths)}', flush=True)
    finally:
        for module, training in modes:
            module.training = training
    features = np.concatenate(chunks)
    if not np.isfinite(features).all():
        raise ValueError('Non-finite source style features')
    return features


class DomainTargetCache:
    def __init__(self, project, paths, owners, folder, mode, update, temperature_multiplier=0.5, initialize=True,
                 temperature_mode='fixed', target_update_rate=1.0):
        self.project, self.paths = Path(project), list(paths)
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.mode, self.update = mode, update
        self.temperature_multiplier, self.temperature_mode = temperature_multiplier, temperature_mode
        self.target_update_rate = target_update_rate
        features, self.mean, self.scale, self.centers, self.temperature = load_initial(project, paths, owners, temperature_multiplier)
        self.hard = np.array([owners[path] for path in paths], dtype=np.int64)
        self.soft = membership(distances(features, self.centers), self.temperature).astype(np.float32)
        self.last_refresh_epoch = 0
        self.total_refresh_time_s = 0.
        atomic_json(self.folder / 'image_index.json', self.paths)
        if initialize:
            self.save_cache(0, distances(features, self.centers))

    def batch(self, indices, device):
        ids = indices.cpu().numpy()
        hard = torch.from_numpy(self.hard[ids]).to(device)
        target = hard if self.mode == 'hard' else torch.from_numpy(self.soft[ids]).to(device)
        return target, hard

    def state_dict(self):
        return dict(centers=self.centers, temperature=self.temperature, hard=self.hard, soft=self.soft,
                    target_update_rate=self.target_update_rate,
                    last_refresh_epoch=self.last_refresh_epoch,
                    total_refresh_time_s=self.total_refresh_time_s)

    def load_state_dict(self, state):
        for key, value in state.items():
            setattr(self, key, value)

    def save_cache(self, epoch, distance):
        np.savez_compressed(self.folder / f'epoch_{epoch:03d}.npz', centers=self.centers,
                            hard=self.hard, soft=self.soft, distances=distance, temperature=self.temperature,
                            target_update_rate=self.target_update_rate)

    def refresh_assignments(self, student, completed_epochs, batch_size, workers):
        started = time.perf_counter()
        from new_experiments.component_ablation.background_domain import extract_background_style_features
        raw, counts = extract_background_style_features(student, self.paths, batch_size, workers, self.project)
        features = (raw.astype(np.float64) - self.mean) / self.scale
        distance = distances(features, self.centers)
        fresh = membership(distance, self.temperature).astype(np.float32)
        previous = self.soft.astype(np.float64)
        self.soft = update_soft_targets(self.soft, fresh, self.target_update_rate)
        middle = (previous + self.soft.astype(np.float64)) / 2
        js = .5 * ((previous * np.log(np.maximum(previous,1e-30)/np.maximum(middle,1e-30))).sum(1)
                   + (self.soft * np.log(np.maximum(self.soft,1e-30)/np.maximum(middle,1e-30))).sum(1))
        folder = self.folder / 'assignment_updates'; folder.mkdir(exist_ok=True)
        np.save(folder / f'epoch_{completed_epochs:03d}_source_features.npy', features)
        np.savez_compressed(folder / f'epoch_{completed_epochs:03d}.npz', centers=self.centers,
            hard=self.hard, assignment_hard=self.soft.argmax(1), soft=self.soft, distances=distance,
            temperature=self.temperature, target_update_rate=self.target_update_rate,
            center_epoch=self.last_refresh_epoch, assignment_epoch=completed_epochs, background_cells=counts)
        elapsed = time.perf_counter() - started
        self.total_refresh_time_s += elapsed
        metrics = dict(completed_epochs=completed_epochs, next_training_epoch=completed_epochs+1,
            center_epoch=self.last_refresh_epoch, centers_refitted=False, hard_alignment_partition_changed=False,
            source_images=len(self.paths), target_update_rate=self.target_update_rate,
            mean_entropy=float(-(self.soft*np.log(np.maximum(self.soft,1e-30))).sum(1).mean()),
            mean_js=float(js.mean()), mean_max_probability=float(self.soft.max(1).mean()),
            assignment_cluster_sizes=np.bincount(self.soft.argmax(1),minlength=2).tolist(),
            temperature=self.temperature, refresh_time_s=elapsed)
        with (folder/'metrics.jsonl').open('a') as stream: stream.write(json.dumps(metrics)+'\n')
        print('ASSIGNMENT_REFRESH '+json.dumps(metrics),flush=True)
        return metrics

    def refresh(self, student, completed_epochs, batch_size, workers):
        started = time.perf_counter()
        from new_experiments.component_ablation.background_domain import extract_background_style_features
        raw, background_counts = extract_background_style_features(student, self.paths, batch_size, workers, self.project)
        np.save(self.folder / 'background_mask_counts.npy', background_counts)
        features = (raw.astype(np.float64) - self.mean) / self.scale
        feature_path = self.folder / 'current_style_features.npy'
        np.save(feature_path, features)
        result_path = self.folder / 'current_kmeans.npz'
        python = self.project / 'stage0-latent_domain_analysis/.venv/bin/python'
        subprocess.run([str(python), str(Path(__file__).with_name('kmeans_fit.py')),
                        '--features', str(feature_path), '--output', str(result_path)], check=True)
        with np.load(result_path, allow_pickle=False) as fit:
            centers = fit['centers'].copy()
            labels = fit['labels']
            swap = np.count_nonzero(labels != self.hard) > np.count_nonzero(1 - labels != self.hard)
            if swap:
                centers = centers[::-1].copy()
            distance = distances(features, centers)
            hard = distance.argmin(1)
            previous_temperature = self.temperature
            margin_median = float(np.median(np.abs(distance[:, 0] - distance[:, 1])))
            if self.temperature_mode == 'source_margin':
                self.temperature = self.temperature_multiplier * margin_median
                if not np.isfinite(self.temperature) or self.temperature <= 0:
                    raise ValueError('Source median distance margin must define a positive temperature')
            fresh_soft = membership(distance, self.temperature).astype(np.float32)
            soft = update_soft_targets(self.soft, fresh_soft, self.target_update_rate)
            metrics = dict(completed_epochs=completed_epochs, next_training_epoch=completed_epochs + 1,
                           center_shift=float(np.linalg.norm(centers-self.centers) /
                                              max(np.linalg.norm(self.centers), 1e-12)),
                           center_movement=np.linalg.norm(centers-self.centers, axis=1).tolist(),
                           center_distance=float(np.linalg.norm(centers[0] - centers[1])),
                           mean_max_probability=float(soft.max(1).mean()),
                           centers=centers.tolist(), cluster_sizes=np.bincount(hard, minlength=2).tolist(),
                           hard_assignment_change_rate=float(np.mean(hard != self.hard)),
                           soft_assignment_drift=float(np.abs(soft-self.soft).sum(1).mean()),
                           target_update_rate=self.target_update_rate,
                           raw_soft_assignment_drift=float(np.abs(fresh_soft-self.soft).sum(1).mean()),
                           raw_mean_max_probability=float(fresh_soft.max(1).mean()),
                           soft_hard_disagreement_rate=float(np.mean(soft.argmax(1) != hard)),
                           mean_entropy=float(-(soft*np.log(np.maximum(soft, 1e-30))).sum(1).mean()),
                           temperature=self.temperature, previous_temperature=previous_temperature,
                           temperature_mode=self.temperature_mode, margin_median=margin_median,
                           median_margin_over_temperature=margin_median / self.temperature,
                           swapped=bool(swap),
                           kmeans_inertia=float(fit['inertia']), kmeans_iterations=int(fit['iterations']),
                           source_images=len(self.paths))
        self.centers, self.hard, self.soft = centers, hard, soft
        self.last_refresh_epoch = completed_epochs
        self.save_cache(completed_epochs, distance)
        metrics['refresh_time_s'] = time.perf_counter() - started
        self.total_refresh_time_s += metrics['refresh_time_s']
        with (self.folder / 'refresh_metrics.jsonl').open('a') as stream:
            stream.write(json.dumps(metrics) + '\n')
        print('ONLINE_REFRESH ' + json.dumps(metrics), flush=True)
        return metrics


def refresh_due(completed_epochs, warmup, interval, last_refresh_epoch):
    return (completed_epochs >= warmup and (completed_epochs - warmup) % interval == 0
            and last_refresh_epoch != completed_epochs)
