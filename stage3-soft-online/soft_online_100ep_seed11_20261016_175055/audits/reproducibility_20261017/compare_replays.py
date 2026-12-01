"""Compare final model, optimizer, EMA, and RNG states of controlled replays."""
import csv
import json
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PAIRS=[('deterministic_original_vs_A','original_det','stage3_det'),
       ('production_original_repeat','original_prod1','original_prod2'),
       ('production_original_vs_A','original_prod1','stage3_prod')]


def compare(a,b):
    totals=dict(tensors=0,differing_tensors=0,max_abs=0.,different_scalars=0,first_differences=[])
    def difference(path):
        if len(totals['first_differences'])<8:totals['first_differences'].append(path)
    def visit(x,y,path):
        if isinstance(x,dict):
            assert x.keys()==y.keys(),path
            for key in x:visit(x[key],y[key],path+'.'+str(key))
        elif isinstance(x,(tuple,list)):
            assert len(x)==len(y),path
            for i,(v,w) in enumerate(zip(x,y)):visit(v,w,path+'.'+str(i))
        elif torch.is_tensor(x):
            totals['tensors']+=1
            if not torch.equal(x,y):
                totals['differing_tensors']+=1;difference(path)
                totals['max_abs']=max(totals['max_abs'],float((x.double()-y.double()).abs().max()))
        elif isinstance(x,np.ndarray):
            if not np.array_equal(x,y):totals['different_scalars']+=1;difference(path)
        elif x!=y:totals['different_scalars']+=1;difference(path)
    visit(a,b,'state')
    totals['equal']=totals['differing_tensors']==0 and totals['different_scalars']==0
    return totals


def state(label):
    name='A_hard_fixed' if label.startswith('stage3') else '04_latent_kway_unique'
    return torch.load(HERE/label/name/'training_state.pt',map_location='cpu')


def main():
    completed={}
    for name,left,right in PAIRS:
        output=HERE/(name+'.json')
        if output.exists():
            result=json.loads(output.read_text())
        else:
            if not all((HERE/v/'replay.json').exists() for v in (left,right)):
                print('PENDING',name);continue
            a,b=state(left),state(right)
            result=dict(left=left,right=right,steps=a['global_step'],sections={})
            assert a['global_step']==b['global_step']==200
            for section in ('model','ema','optimizer','discriminators','critic_optimizers','torch_rng','cuda_rng','numpy_rng','python_rng'):
                result['sections'][section]=compare(a[section],b[section])
            result['best_val_loss']=[a['best_val_loss'],b['best_val_loss']]
            result['all_sections_exact']=all(v['equal'] for v in result['sections'].values())
            del a,b
            output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        completed[name]=result
        print(name,'all_exact',result['all_sections_exact'],'model',result['sections']['model'],flush=True)
    (HERE/'controlled_replay_comparison.json').write_text(json.dumps(completed,ensure_ascii=False,indent=2)+'\n')
    timing=[]
    for label in ('original_det','stage3_det','original_prod1','original_prod2','stage3_prod'):
        meta_path=HERE/label/'replay.json'
        if not meta_path.exists():continue
        meta=json.loads(meta_path.read_text())
        folder='A_hard_fixed' if label.startswith('stage3') else '04_latent_kway_unique'
        with (HERE/label/folder/'metrics/metrics_epoch.csv').open() as stream:row=list(csv.DictReader(stream))[-1]
        timing.append(dict(replay=label,gpu=meta['gpu'],backend=meta['backend'],steps=200,
                           train_time_s=float(row['train_time_s']),mean_step_s=float(row['train_time_s'])/200,
                           train_loss=float(row['train_loss']),val_loss=float(row['val_loss'])))
    with (HERE/'controlled_replay_timing.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(timing[0]));writer.writeheader();writer.writerows(timing)


if __name__=='__main__':main()
