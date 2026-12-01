"""Compare last-refresh temperature targets on one shared final-model forward pass."""
import argparse,csv,itertools,json,os,random,sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parent

def entropy(q):return -(q.astype(np.float64)*np.log(np.maximum(q.astype(np.float64),1e-30))).sum(1)
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--experiment',choices=['M01','M04'],required=True);args=parser.parse_args()
 folder=Path(json.loads((ROOT/'experiment_paths.json').read_text())[args.experiment]);snapshot=folder.parent/'source_snapshot';sys.path.insert(0,str(snapshot))
 from new_experiments.component_ablation.bootstrap import setup
 setup(snapshot)
 from utils.comparison_training import prepare_data
 from new_experiments.component_ablation.latent_domain import IndexedDomainDataset,indexed_domain_collate,soft_domain_loss,membership,update_soft_targets
 from new_experiments.component_ablation.discriminator import KWayDiscriminator,dann_coefficient
 from nets.yolo import YoloBody
 from nets.yolo_training import Loss
 assert torch.cuda.device_count()==1
 torch.set_num_threads(2);torch.manual_seed(11);np.random.seed(11);random.seed(11)
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 state=torch.load(folder/'training_state.pt',map_location='cpu');assert state['epoch']==100
 config=state['config'];cache=np.load(folder/'domain_cache/epoch_095.npz');old=np.load(folder/'domain_cache/epoch_085.npz');rate=float(cache['target_update_rate'])
 actual=state['latent_domain']['soft'];assert np.array_equal(actual,cache['soft'])
 assert np.array_equal(actual,update_soft_targets(old['soft'],membership(cache['distances'],float(cache['temperature'])).astype(np.float32),rate))
 counter_temperature=.5*float(np.median(np.abs(cache['distances'][:,0]-cache['distances'][:,1])))
 counter=update_soft_targets(old['soft'],membership(cache['distances'],counter_temperature).astype(np.float32),rate)
 assert np.isfinite(counter).all() and np.allclose(counter.sum(1),1)
 _,_,_,rows,records,owners,_,_=prepare_data('latent_unique');paths=sorted(records)
 assert paths==json.loads((folder/'domain_cache/image_index.json').read_text()) and len(paths)==12742
 dataset=IndexedDomainDataset(rows,records,owners,4,100);dataset.base.epoch_now=99
 loader=DataLoader(dataset,batch_size=12,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(11),collate_fn=indexed_domain_collate)
 model=YoloBody([640,640],4,'s',pretrained=False).cuda().train();model.load_state_dict(state['model'],strict=True)
 discriminator=KWayDiscriminator(2,input_channels=512).cuda().train();discriminator.load_state_dict(state['discriminators'][0],strict=True)
 loss_fn=Loss(model);coefficient=dann_coefficient(state['global_step'],100*len(loader));weight=config['adversarial_weight']
 out=ROOT/'results'/args.experiment;out.mkdir(exist_ok=True)
 np.savez_compressed(out/'targets.npz',actual=actual,counterfactual=counter,fixed_temperature=float(cache['temperature']),counter_temperature=counter_temperature,target_update_rate=rate)
 rows_out=[];sampled=[]
 for step,(images,boxes,_,indices) in enumerate(itertools.islice(loader,64)):
  outputs=model(images.cuda());q=torch.from_numpy(actual[indices.numpy()]).cuda();qc=torch.from_numpy(counter[indices.numpy()]).cuda()
  detection=loss_fn(outputs[:5],boxes.cuda())*config['detection_weight']
  domain,logits=soft_domain_loss(discriminator,outputs[5],q,coefficient);domain=domain*weight
  changed=-(qc.detach()*logits.log_softmax(1)).sum(1).mean()*weight
  features=[outputs[7],outputs[6],outputs[5]]
  gd=torch.autograd.grad(detection,features,retain_graph=True);ga=torch.autograd.grad(domain,features,retain_graph=True);gc=torch.autograd.grad(changed,features)
  for layer,d,a,c in zip(['feat1_80x80','feat2_40x40','feat3_20x20'],gd,ga,gc):
   nd,na,nc=float(d.norm()),float(a.norm()),float(c.norm())
   row=dict(experiment=args.experiment,batch=step,layer=layer,detection_norm=nd,actual_domain_norm=na,counter_domain_norm=nc,actual_ratio=na/max(nd,1e-30),counter_ratio=nc/max(nd,1e-30),actual_detection_cosine=float((d*a).sum())/max(nd*na,1e-30),counter_detection_cosine=float((d*c).sum())/max(nd*nc,1e-30),domain_pair_cosine=float((a*c).sum())/max(na*nc,1e-30),relative_gradient_difference=float((a-c).norm())/max(na,1e-30),actual_domain_loss=float(domain),counter_domain_loss=float(changed))
   assert all(np.isfinite(v) for v in row.values() if isinstance(v,(float,int)))
   rows_out.append(row)
  sampled.extend(paths[i] for i in indices.tolist())
  if step%16==0:print(args.experiment,'paired_batches',step+1,64,flush=True)
  del outputs,q,qc,detection,domain,changed,features,gd,ga,gc,d,a,c,logits
 with (out/'gradients.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows_out[0]));w.writeheader();w.writerows(rows_out)
 assert len(rows_out)==192 and len(sampled)==768
 write(out/'sampled_images.json',sampled)
 write(out/'completion.json',dict(complete=True,experiment=args.experiment,checkpoint=str(folder/'training_state.pt'),epoch=100,refresh_epoch=95,old_target_epoch=85,seed=11,batches=64,batch_size=12,gpu=os.environ['CUDA_VISIBLE_DEVICES'],target_update_rate=rate,fixed_temperature=float(cache['temperature']),counter_temperature=counter_temperature,actual_entropy=float(entropy(actual).mean()),counter_entropy=float(entropy(counter).mean()),target_js=float((entropy((actual+counter)/2)-(entropy(actual)+entropy(counter))/2).mean()),shared_forward=True,optimizer_updates=0,grl_coefficient=coefficient,domain_weight=weight,limitation='Instantaneous final-model sensitivity; not a retrained trajectory or early best-EMA explanation.'))
 print('COMPLETE',args.experiment,flush=True)
if __name__=='__main__':main()
