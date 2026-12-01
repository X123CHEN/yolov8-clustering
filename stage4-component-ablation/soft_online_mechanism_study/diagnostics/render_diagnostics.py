"""Render saved diagnostic metrics and indexed representative images."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from cache_diagnostics import ROOT, csv_write

out=ROOT/'results/figures'
out.mkdir(parents=True,exist_ok=True)
rows=list(csv.DictReader((ROOT/'results/cache_diagnostics/refresh_metrics.csv').open()))
fig,axes=plt.subplots(2,3,figsize=(14,7),constrained_layout=True)
for tag in ['T19','T29','T30']:
    r=[x for x in rows if x['experiment']==tag]
    for ax,key,label in zip(axes.flat,['temperature','label_change','target_js','target_entropy','nearest_mean','far_high_confidence_fraction'],
                           ['Actual temperature','Aligned hard-label change','Target JS (nats)','Target entropy (nats)','Mean nearest squared distance','P(max fresh q >= .9 | farthest 5%)']):
        ax.plot([int(x['epoch']) for x in r],[float(x[key]) for x in r],marker='.',label=tag)
        ax.set(xlabel='Refresh epoch',ylabel=label);ax.grid(alpha=.2)
axes[0,0].legend()
fig.savefig(out/'refresh_trajectories.png',dpi=180);plt.close(fig)
reps=list(csv.DictReader((ROOT/'results/cache_diagnostics/representative_images.csv').open()))
for epoch in ['0','25']:
    selected=[r for r in reps if r['experiment']=='T19' and r['epoch']==epoch]
    canvas=Image.new('RGB',(4*256,6*215),'white');draw=ImageDraw.Draw(canvas)
    for i,r in enumerate(selected):
        x,y=(i%4)*256,(i//4)*215
        with Image.open(r['image']) as im:
            canvas.paste(ImageOps.contain(im.convert('RGB'),(250,175)),(x,y+35))
        draw.text((x+3,y+2),f"c{r['cluster']} {r['kind']} H={float(r['entropy']):.3f}",fill='black')
        draw.text((x+3,y+17),Path(r['image']).stem,fill='black')
    canvas.save(out/f'T19_epoch{epoch}_representatives.jpg')
summary=[]
for tag in ['T02','T19','T29','T30']:
    r=list(csv.DictReader((ROOT/'results/gradient_probes'/tag/'layer_gradients.csv').open()))
    for layer in ['feat1_80x80','feat2_40x40','feat3_20x20']:
        g=[x for x in r if x['layer']==layer]
        summary.append(dict(experiment=tag,epoch=100,layer=layer,batches=len(g),
            ratio_median=float(np.median([float(x['ratio']) for x in g])),
            cosine_mean=float(np.mean([float(x['cosine']) for x in g]))))
csv_write(ROOT/'results/gradient_probes/summary.csv',summary)
print('Figures and layer-gradient summary complete.')
