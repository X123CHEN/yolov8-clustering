"""Describe country/cluster association for the initial and refreshed source targets."""
import csv
import numpy as np
from sklearn.metrics import normalized_mutual_info_score
from common import ROOT, read, csv_write


def main():
    methods = read(ROOT/'locked_plan.json')['methods']
    for fold in read(ROOT/'locked_plan.json')['folds']:
        folder = ROOT/'folds'/fold
        metadata = list(csv.DictReader((folder/'project/stage0-latent_domain_analysis/results/final_cluster_labels.csv').open()))
        countries = {r['image_path']: r['country'] for r in metadata}
        for method, name in methods.items():
            run = folder/'runs'/name
            paths = read(run/'domain_cache/image_index.json')
            labels_country = [countries[p] for p in paths]
            rows = []
            for cache in sorted((run/'domain_cache').glob('epoch_*.npz')):
                epoch = int(cache.stem.split('_')[1])
                labels = np.load(cache)['hard']
                nmi = float(normalized_mutual_info_score(labels_country, labels))
                for country in sorted(set(labels_country)):
                    ids = [i for i, c in enumerate(labels_country) if c == country]
                    for cluster in [0, 1]:
                        n = int((labels[ids] == cluster).sum())
                        rows.append(dict(fold=fold, method=method, epoch=epoch, country=country,
                            cluster=cluster, images=n, fraction_within_country=n/len(ids),
                            fraction_within_cluster=n/max(int((labels == cluster).sum()), 1), NMI_country_cluster=nmi))
            csv_write(run/'country_cluster_trajectory.csv', rows)


if __name__ == '__main__':
    main()
