"""Check reference-loss parity, alignment switches and short actual training."""
import ast
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

suite=Path(__file__).resolve().parent
snap=suite/'source_snapshot'
m=json.loads((suite/'run_manifest.json').read_text())
sys.path.insert(0,str(snap))
import torch
from torch.nn import functional as F
from new_experiments.component_ablation.alignment import supcon_loss,content_alignment
from utils.comparison_training import domain_triplet
from component_config import resolve

def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')

def numeric():
    source=Path('/data4/czh/yolov8-cluster/yolov8-pytorch-master-main/core/loss.py')
    tree=ast.parse(source.read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='SupConLoss_feats')
    scope=dict(torch=torch,F=F)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),scope)
    reference=scope['SupConLoss_feats']
    torch.manual_seed(11)
    results=[]
    for labels in ([0,0,1,1,2,3],[0,1,2,3],[0,0,0],[1],[]):
        x=torch.randn(len(labels),12,dtype=torch.float64,requires_grad=True)
        y=torch.tensor(labels,dtype=torch.long)
        a=supcon_loss(x,y); b=reference(x,y)
        ga=torch.autograd.grad(a,x)[0]; gb=torch.autograd.grad(b,x)[0]
        torch.testing.assert_close(a,b,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(ga,gb,rtol=1e-12,atol=1e-12)
        assert torch.isfinite(a) and torch.isfinite(ga).all()
        results.append(dict(labels=labels,loss=float(a)))
    f3=torch.randn(2,8,5,5,requires_grad=True); f2=torch.randn(2,4,10,10,requires_grad=True)
    outputs=[None]*5+[f3,f2]
    targets=torch.tensor([[0,0,.3,.3,.2,.2],[0,1,.7,.7,.2,.2],[1,0,.3,.3,.2,.2],[1,1,.7,.7,.2,.2]])
    domains=torch.tensor([0,1])
    direct,n=domain_triplet(outputs,targets,domains,2)
    routed,k=content_alignment(outputs,targets,domains,2,'triplet')
    assert n==k
    torch.testing.assert_close(direct,routed,rtol=0,atol=0)
    for mode in ('none','supcon'):
        loss,anchors=content_alignment(outputs,targets,domains,2,mode)
        grads=torch.autograd.grad(loss,(f3,f2),retain_graph=True)
        assert all(torch.isfinite(g).all() for g in grads)
        if mode=='none': assert float(loss)==0 and anchors==0 and all(g.count_nonzero()==0 for g in grads)
        else: assert anchors==8 and all(g.norm()>0 for g in grads)
    loss,anchors=content_alignment(outputs,targets[:0],domains,2,'supcon')
    assert float(loss)==0 and anchors==0
    assert all(g.count_nonzero()==0 for g in torch.autograd.grad(loss,(f3,f2)))
    c=resolve(m['experiment']); old=resolve('J02_student_r050_soft_centers')
    allowed={'experiment','title','gpu','align_type','fab','reference_experiment','change_summary','hypothesis'}
    differences={k:[old.get(k),c.get(k)] for k in old.keys()|c.keys() if old.get(k)!=c.get(k)}
    assert set(differences)<=allowed, differences
    write(suite/'checks/numeric.json',dict(passed=True,reference_cases=results,configuration_differences=differences))

def environment(gpu):
    output=subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    uuid,mem,util=map(str.strip,output.strip().split(','))
    assert int(mem)<100 and int(util)<=5, output
    return dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=uuid,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MPLBACKEND='Agg',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1')

def smoke(gpu,jobs):
    env=environment(gpu)
    for label,root,name,mode in jobs:
        out=suite/'checks'/label; out.mkdir()
        cmd=[m['python'],'-u',str(root/'train_components.py'),'--experiment',name,'--results_path',str(out),'--smoke_steps','2']
        if mode: cmd+=['--align_type',mode]
        write(out/'command.json',cmd)
        with (out/'process.log').open('w') as log:
            subprocess.run(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        config=json.loads((out/name/'run_config.json').read_text())
        epoch=json.loads((out/name/'epoch_audit.jsonl').read_text().splitlines()[0])
        expected=mode or ('supcon' if name==m['experiment'] else 'triplet')
        assert epoch['images_seen']==24 and epoch['discriminator_updates']==[2]
        if expected=='supcon':
            assert config['align_type']=='supcon' and not config['triplet_enabled'] and config['triplet_weight']==0
            assert epoch['loss_supcon']>0 and epoch['valid_alignment_anchors']>0 and epoch['valid_triplet_anchors']==0
            assert epoch['gradient_checks'][0]['supcon']>0
        if expected=='none':
            assert config['alignment_weight']==0 and not config['triplet_enabled'] and not config['supcon_enabled']
            assert epoch['loss_alignment']==0 and epoch['valid_alignment_anchors']==0
        print(label+' passed',flush=True)

if __name__=='__main__':
    numeric()
    oldname='J02_student_r050_soft_centers'
    jobs=[(4,[('supcon_smoke',snap,m['experiment'],None)]),
          (5,[('original_fab_smoke',Path(m['source_reference']),oldname,None),('fab_smoke',snap,oldname,'triplet')]),
          (6,[('none_smoke',snap,m['experiment'],'none')])]
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(smoke,*job) for job in jobs]
        for future in futures: future.result()
    a=torch.load(suite/'checks/original_fab_smoke'/oldname/'training_state.pt',map_location='cpu')
    b=torch.load(suite/'checks/fab_smoke'/oldname/'training_state.pt',map_location='cpu')
    for key in ('model','ema'):
        assert a[key].keys()==b[key].keys()
        for name in a[key]: torch.testing.assert_close(a[key][name],b[key][name],rtol=0,atol=0)
    for left,right in zip(a['discriminators'],b['discriminators']):
        for name in left: torch.testing.assert_close(left[name],right[name],rtol=0,atol=0)
    assert a['global_step']==b['global_step']==2
    write(suite/'verification.json',dict(passed=True,reference_loss_and_gradient_parity=True,fab_two_step_student_ema_discriminator_exact=True,
       switches=['none','triplet','supcon'],supcon_real_backward=True,config_only_alignment_changed=True))
    print('ALL_CHECKS_PASSED',flush=True)
