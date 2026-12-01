"""Single-refresh temperature interventions on observed distances and previous targets."""
import numpy as np
from cache_diagnostics import ROOT, read, csv_write, entropy, js, membership
from pathlib import Path

rows=[]
paths=read(ROOT/'experiment_paths.json')
for tag in ['T19','T29','T30']:
    files=sorted((Path(paths[tag])/'domain_cache').glob('epoch_*.npz'))
    with np.load(files[0]) as initial:
        temperature=float(initial['temperature'])
        previous=initial['soft'].astype(float)
    for file in files[1:]:
        with np.load(file) as cache:
            q=cache['soft'].astype(float)
            fixed=membership(cache['distances'],temperature)
            mixed=.5*previous+.5*fixed
            rows.append(dict(experiment=tag,epoch=int(file.stem.split('_')[1]),initial_temperature=temperature,
                current_temperature=float(cache['temperature']),actual_entropy=float(entropy(q).mean()),
                fixed_temperature_entropy=float(entropy(mixed).mean()),temperature_intervention_js=float(js(q,mixed).mean()),
                actual_step_js=float(js(q,previous).mean())))
            previous=q
csv_write(ROOT/'results/cache_diagnostics/temperature_counterfactual.csv',rows)
