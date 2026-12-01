"""Fit source-training K-means in the stage-zero statistics environment."""
import argparse
import os

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '2'

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    features = np.load(args.features, allow_pickle=False)
    with threadpool_limits(limits=2):
        model = KMeans(n_clusters=2, init='k-means++', n_init=10,
                       random_state=2, max_iter=300, tol=1e-4,
                       algorithm='lloyd').fit(features)
    np.savez(args.output, centers=model.cluster_centers_, labels=model.labels_,
             inertia=model.inertia_, iterations=model.n_iter_)


if __name__ == '__main__':
    main()
