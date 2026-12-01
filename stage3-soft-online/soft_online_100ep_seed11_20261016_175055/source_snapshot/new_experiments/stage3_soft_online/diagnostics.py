"""Source-only assignment geometry and temperature sensitivity."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from utils.comparison_training import prepare_data, atomic_json
from new_experiments.stage3_soft_online.latent_domain import load_initial, distances, membership


def describe(values):
    return dict(mean=float(values.mean()), std=float(values.std()), min=float(values.min()),
                max=float(values.max()), **{f'P{q}': float(np.percentile(values, q)) for q in (10,25,50,75,90)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.suite / 'run_manifest.json').read_text())
    output = args.suite / 'diagnostic'
    output.mkdir(exist_ok=True)
    _, _, _, _, records, owners, _, _ = prepare_data('latent_unique')
    paths = sorted(records)
    features, _, _, centers, temperature = load_initial(manifest['project'], paths, owners)
    distance = distances(features, centers)
    delta = np.abs(distance[:, 0]-distance[:, 1])
    relative = delta / np.maximum(distance.sum(1), 1e-12)
    summary = dict(source_images=len(paths), cluster_sizes=np.bincount(distance.argmin(1)).tolist(),
                   delta=describe(delta), relative_margin=describe(relative),
                   training_temperature=temperature, temperature_multiplier=.5,
                   distance0=describe(distance[:,0]), distance1=describe(distance[:,1]))
    with (output / 'assignment_diagnostics.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['image_path','hard','distance0','distance1','delta','relative_margin','p0','p1','pmax','entropy'])
        soft = membership(distance, temperature)
        entropy = -(soft*np.log(np.maximum(soft, 1e-300))).sum(1)
        for i, path in enumerate(paths):
            writer.writerow([path, int(distance[i].argmin()), *distance[i], delta[i], relative[i],
                             *soft[i], soft[i].max(), entropy[i]])
    for name, values in [('distance0',distance[:,0]), ('distance1',distance[:,1]),
                         ('delta',delta), ('relative_margin',relative)]:
        fig, ax = plt.subplots()
        ax.hist(values, bins=60)
        ax.set(xlabel=name, ylabel='Source training images')
        fig.tight_layout()
        fig.savefig(output / f'{name}_distribution.png', dpi=160)
        plt.close(fig)
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12,4))
    for alpha in (.25,.5,1.,2.):
        probability = membership(distance, alpha*np.median(delta))
        pmax = probability.max(1)
        ent = -(probability*np.log(np.maximum(probability,1e-300))).sum(1)
        rows.append(dict(alpha=alpha, temperature=alpha*np.median(delta), pmax_mean=pmax.mean(),
                         mean_entropy=ent.mean(), **{
                             f'pmax_{lo:.1f}_{hi:.1f}': np.mean((pmax >= lo) & ((pmax < hi) if hi < 1 else (pmax <= hi)))
                             for lo,hi in zip((.5,.6,.7,.8,.9),(.6,.7,.8,.9,1.))}))
        axes[0].hist(pmax,bins=40,histtype='step',label=f'alpha={alpha}')
        axes[1].hist(ent,bins=40,histtype='step',label=f'alpha={alpha}')
    for ax, name in zip(axes, ('pmax', 'entropy')):
        ax.set(xlabel=name, ylabel='Source training images'); ax.legend()
    fig.tight_layout(); fig.savefig(output / 'temperature_sensitivity.png',dpi=160); plt.close(fig)
    with (output / 'temperature_sensitivity.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary.update(mean_entropy=float(entropy.mean()), temperature_sensitivity=rows)
    atomic_json(output / 'summary.json', summary)
    text = ['# 源训练集潜在域分配诊断', '',
            f'源训练图像：{len(paths)}；簇大小：{summary["cluster_sizes"]}。', '',
            f'Δ中位数：{np.median(delta):.6f}；相对margin中位数：{np.median(relative):.6f}。', '',
            f'正式温度：0.5 × median(Δ) = {temperature:.6f}，训练全程固定。', '',
            'pmax与entropy描述给定温度下的软归属；原始几何分布见距离、Δ和相对margin图。', '',
            '| alpha | temperature | mean pmax | mean entropy |', '|---:|---:|---:|---:|']
    text.extend(f'| {r["alpha"]} | {r["temperature"]:.6f} | {r["pmax_mean"]:.6f} | {r["mean_entropy"]:.6f} |' for r in rows)
    (output / '诊断报告.md').write_text('\n'.join(text)+'\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
