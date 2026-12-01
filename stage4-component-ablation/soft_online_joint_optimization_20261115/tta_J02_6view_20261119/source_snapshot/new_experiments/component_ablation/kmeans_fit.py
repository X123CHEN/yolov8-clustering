"""Fit source-training K-means in the stage-zero statistics environment."""
import argparse
import json
import os

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '2'

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits


def soft_center_fit(features, centers, temperature, max_iter=300, tol=1e-4):
    """Minimize fixed-temperature entropy-regularized squared distortion."""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Soft center fitting requires positive finite temperature')
    centers = centers.astype(np.float64, copy=True)
    def expectation(current):
        distance = np.stack([np.square(features - c).sum(1) for c in current], axis=1)
        logits = -distance / temperature
        peak = logits.max(1, keepdims=True)
        weights = np.exp(logits - peak)
        total = weights.sum(1, keepdims=True)
        q = weights / total
        objective = float((-temperature * (peak[:, 0] + np.log(total[:, 0]))).mean())
        return q, objective
    q, objective = expectation(centers)
    trajectory = [objective]
    for iteration in range(1, max_iter + 1):
        mass = q.sum(0)
        if not np.isfinite(mass).all() or np.any(mass <= 0):
            raise ValueError('Soft center fit has invalid cluster mass')
        updated = q.T @ features / mass[:, None]
        movement = float(np.linalg.norm(updated - centers) / max(np.linalg.norm(centers), 1e-12))
        centers = updated
        q, objective = expectation(centers)
        if not np.isfinite(objective) or objective > trajectory[-1] + 1e-8 * max(abs(trajectory[-1]), 1.):
            raise ValueError('Soft center objective must be finite and nonincreasing')
        trajectory.append(objective)
        if movement <= tol:
            break
    report = dict(temperature=float(temperature), iterations=iteration, converged=movement <= tol,
                  relative_movement=movement, objective=trajectory, soft_mass=q.sum(0).tolist(),
                  mean_max_probability=float(q.max(1).mean()),
                  center_distance=float(np.linalg.norm(centers[0] - centers[1])))
    return centers, q.argmax(1), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--soft-temperature', type=float)
    parser.add_argument('--fit-report')
    args = parser.parse_args()
    features = np.load(args.features, allow_pickle=False)
    with threadpool_limits(limits=2):
        model = KMeans(n_clusters=2, init='k-means++', n_init=10,
                       random_state=2, max_iter=300, tol=1e-4,
                       algorithm='lloyd').fit(features)
        centers, labels = model.cluster_centers_, model.labels_
        extra = {}
        if args.soft_temperature is not None:
            centers, labels, report = soft_center_fit(features, centers, args.soft_temperature)
            extra = dict(hard_initial_centers=model.cluster_centers_,
                         soft_objective=np.array(report['objective']), soft_iterations=report['iterations'],
                         soft_converged=report['converged'], soft_mass=np.array(report['soft_mass']))
            if args.fit_report:
                with open(args.fit_report, 'w') as stream:
                    json.dump(report, stream, indent=2)
    np.savez(args.output, centers=centers, labels=labels,
             inertia=model.inertia_, iterations=model.n_iter_, **extra)


if __name__ == '__main__':
    main()
