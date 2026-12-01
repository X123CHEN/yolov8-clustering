"""Plot the recorded trajectory divergence and per-domain outcome differences."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
with (HERE/'epoch_trajectory.csv').open() as stream: rows=list(csv.DictReader(stream))
with (HERE/'warmup_comparison.csv').open() as stream: warmup=list(csv.DictReader(stream))
with (HERE/'seven_domain_delta.csv').open() as stream: domains=list(csv.DictReader(stream))
fig,axes=plt.subplots(2,2,figsize=(13,8))
for name,color in [('Stage2','#2563eb'),('A','#dc2626')]:
    data=[r for r in rows if r['experiment']==name]
    epochs=[int(r['epoch']) for r in data]
    axes[0,0].plot(epochs,[float(r['val_loss']) for r in data],label=name,color=color)
    axes[1,0].plot(epochs,[float(r['train_time_s']) for r in data],label=name,color=color,alpha=.8)
axes[0,0].set(xlabel='Epoch',ylabel='Source validation detection loss',title='Same recipe, different trajectories')
axes[1,0].set(xlabel='Epoch',ylabel='Training batch time / seconds',title='Recorded timing variation')
for pair,color in [('A/C','#7c3aed'),('B/D','#059669')]:
    data=[r for r in warmup if r['pair']==pair]
    axes[0,1].plot([int(r['epoch']) for r in data],[float(r['val_loss_difference']) for r in data],label=pair,color=color,marker='o')
axes[0,1].axhline(0,color='black',linewidth=.7)
axes[0,1].set(xlabel='Warmup epoch (before any online update)',ylabel='Right minus left validation loss',title='Identical methods already diverge before Online')
labels=['Japan','India','US','Norway','Czech','China-D','China-M']
values=[float(r['difference_pp']) for r in domains]
axes[1,1].bar(labels,values,color=['#2563eb' if v>=0 else '#dc2626' for v in values])
axes[1,1].axhline(0,color='black',linewidth=.7)
axes[1,1].set(ylabel='A minus Stage2 / percentage points',title='VOC AP50 differences by test domain')
for ax in axes.flat:
    ax.grid(axis='y',alpha=.2)
for ax in (axes[0,0],axes[0,1],axes[1,0]):ax.legend()
fig.tight_layout();fig.savefig(HERE/'reproducibility_evidence.png',dpi=180)
