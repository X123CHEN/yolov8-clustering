"""Fit independent two-country source artifacts using frozen per-image vectors."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import normalized_mutual_info_score
from common import ROOT, read, write, csv_write

PROJECT = ROOT.parents[2]
COUNTRIES = ['India', 'Japan', 'United_States']


def records(path):
    result = {}
    for line in path.read_text().splitlines():
        if line.strip():
            parts = line.split()
            image = str(Path(parts[0]).resolve(strict=True))
            result[image] = ' '.join([image]+parts[1:])
    return result


def main():
    stage0 = PROJECT/'stage0-latent_domain_analysis'
    meta = read(stage0/'features/extraction_metadata.json')
    # These existing digests replace three fresh full-image feature extractions.
    for path, expected in [(PROJECT/'model_data/yolov8_s.pth', meta['weights_sha256']),
                           (PROJECT/'nets/backbone.py', meta['backbone_sha256'])]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path
    assert meta['frozen'] and meta['eval_mode'] and meta['sample_count'] == 12742
    metadata = list(csv.DictReader((stage0/'features/metadata.csv').open()))
    raw = np.load(stage0/'features/style_features.npy', mmap_mode='r')
    assert raw.shape == (len(metadata), 256)
    train = {c: records(PROJECT/f'datasets/RDD2022/ImageSets/{c}_train.txt') for c in COUNTRIES}
    valid = {c: records(PROJECT/f'datasets/RDD2022/ImageSets/{c}_val.txt') for c in COUNTRIES}
    for heldout in COUNTRIES:
        folder = ROOT/'folds'/heldout
        if (folder/'artifacts_complete.json').exists():
            continue
        countries = [c for c in COUNTRIES if c != heldout]
        private = folder/'project'
        data = private/'stage0-latent_domain_analysis'
        for name in ['features', 'results', 'domain_splits']:
            (data/name).mkdir(parents=True, exist_ok=True)
        (private/'model_data').symlink_to(PROJECT/'model_data', target_is_directory=True)
        (data/'.venv').symlink_to(stage0/'.venv', target_is_directory=True)
        (private/'latent_domain_analysis').symlink_to(data, target_is_directory=True)
        chosen = [i for i, row in enumerate(metadata) if row['country'] in countries]
        rows = [metadata[i] for i in chosen]
        paths = [row['image_path'] for row in rows]
        annotations = {p: line for c in countries for p, line in train[c].items()}
        validation = {p: line for c in countries for p, line in valid[c].items()}
        excluded = set(train[heldout]) | set(valid[heldout])
        assert set(paths) == set(annotations)
        assert not (set(paths) & (set(validation) | excluded))
        assert not (set(validation) & excluded)
        features = np.asarray(raw[chosen], dtype=np.float32)
        scaler = StandardScaler().fit(features.astype(np.float64))
        x = scaler.transform(features.astype(np.float64))
        model = KMeans(n_clusters=2, init='k-means++', n_init=10, random_state=2,
                       max_iter=300, tol=1e-4, algorithm='lloyd').fit(x)
        distance = np.stack([np.square(x-c).sum(1) for c in model.cluster_centers_], axis=1)
        labels = distance.argmin(1)
        assert np.array_equal(labels, model.labels_) and set(labels) == {0, 1}
        temperature = float(0.5*np.median(np.abs(distance[:, 0]-distance[:, 1])))
        logits = -distance/temperature
        soft = np.exp(logits-logits.max(1, keepdims=True)); soft /= soft.sum(1, keepdims=True)
        np.save(data/'features/style_features.npy', features)
        csv_write(data/'features/metadata.csv', rows)
        np.save(data/'results/scaler_mean.npy', scaler.mean_)
        np.save(data/'results/scaler_scale.npy', scaler.scale_)
        np.save(data/'results/cluster_centers.npy', model.cluster_centers_)
        np.savez(data/'results/initial_targets.npz', hard=labels, soft=soft.astype(np.float32), temperature=temperature)
        csv_write(data/'results/final_cluster_labels.csv', [dict(image_path=p, country=r['country'], split='train', latent_domain=int(k))
                  for p, r, k in zip(paths, rows, labels)])
        by_cluster = [[annotations[p] for p, k in zip(paths, labels) if k == c] for c in [0, 1]]
        for c in [0, 1]:
            (data/f'domain_splits/Cluster_{c}_train.txt').write_text('\n'.join(by_cluster[c])+'\n')
        pairs = [by_cluster[0][i % len(by_cluster[0])]+'&'+by_cluster[1][i % len(by_cluster[1])]
                 for i in range(max(map(len, by_cluster)))]
        (data/'domain_splits/combined_train.txt').write_text('\n'.join(pairs)+'\n')
        (data/'domain_splits/combined_val.txt').write_text('\n'.join(validation[p] for p in sorted(validation))+'\n')
        counts = []
        for country in countries:
            country_indices = [i for i, row in enumerate(rows) if row['country'] == country]
            for cluster in [0, 1]:
                n = sum(int(labels[i]) == cluster for i in country_indices)
                counts.append(dict(country=country, cluster=cluster, images=n,
                    fraction_within_country=n/len(country_indices),
                    fraction_within_cluster=n/int((labels == cluster).sum())))
        csv_write(folder/'country_cluster.csv', counts)
        country_ids = [countries.index(row['country']) for row in rows]
        semantic = dict(NMI_country_cluster=float(normalized_mutual_info_score(country_ids, labels)), counts=counts)
        write(folder/'initial_semantics.json', semantic)
        representatives = []
        canvas = Image.new('RGB', (4*256, 2*205), 'white')
        draw = ImageDraw.Draw(canvas)
        for cluster in [0, 1]:
            indices = np.where(labels == cluster)[0]
            order = indices[np.argsort(distance[indices, cluster], kind='stable')[:4]]
            for rank, index in enumerate(order):
                representatives.append(dict(cluster=cluster, rank=rank+1, country=rows[index]['country'], image_path=paths[index], distance=float(distance[index, cluster])))
                with Image.open(paths[index]) as original:
                    image = original.convert('RGB'); image.thumbnail((250, 170))
                    canvas.paste(image, (rank*256, cluster*205+25))
                draw.text((rank*256+3, cluster*205+3), f'C{cluster}: {rows[index]["country"]}', fill='black')
        canvas.save(folder/'cluster_representatives.jpg')
        csv_write(folder/'representatives.csv', representatives)
        provenance = dict(complete=True, heldout=heldout, training_countries=countries,
                         train_images=len(paths), validation_images=len(validation), K=2,
                         initial_temperature=temperature, pretrained_vector_cache=str(stage0/'features'),
                         cached_extraction=meta, scaler_refit=True, centers_refit=True,
                         excluded_heldout_images=len(excluded), fitted_on_training_only=True,
                         initialization_weights=str(PROJECT/'model_data/yolov8_s.pth'),
                         NMI_country_cluster=semantic['NMI_country_cluster'])
        write(folder/'artifacts_complete.json', provenance)
        print('FOLD_READY', heldout, len(paths), len(validation), semantic['NMI_country_cluster'], flush=True)
    write(ROOT/'fold_preparation_complete.json', dict(complete=True, folds=COUNTRIES, K=2))


if __name__ == '__main__':
    main()
