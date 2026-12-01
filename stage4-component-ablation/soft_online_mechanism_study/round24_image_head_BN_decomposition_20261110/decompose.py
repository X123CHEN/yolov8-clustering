"""Separate frozen-head parameter adaptation from BN running-buffer changes."""
import copy,os,sys
from pathlib import Path
import numpy as np
import torch
from common import ROOT,read,write,csv_write


def main():
    cfg=read(ROOT/'diagnosis_config.json');assert not (ROOT/'completion.json').exists()
    assert int(os.environ['CUDA_VISIBLE_DEVICES']) in [0,1,4,5]
    torch.set_num_threads(2);torch.manual_seed(11);torch.use_deterministic_algorithms(True)
    sys.path.insert(0,cfg['source_snapshot'])
    from new_experiments.component_ablation.discriminator import KWayDiscriminator
    cache=Path(cfg['source_cache']);summary=[];per=[]
    for anchor in cfg['anchors']:
        folder=cache/anchor;ref=read(folder/'completion.json');paired=torch.load(ref['checkpoint'],map_location='cpu');old=paired['discriminators'][0];del paired
        adapted=torch.load(folder/'adapted_head.pt',map_location='cpu')['head']
        head=KWayDiscriminator(2,input_channels=512).cuda().requires_grad_(False);params=set(dict(head.named_parameters()))
        ids=read(folder/'source_cohort.json')['test'];features=np.load(folder/'source_feat3.npy',mmap_mode='r');cut=ref['train_images'];q=np.load(folder/'actual_soft_targets.npy')[cut:]
        predictions={}
        for mode in ['eval','train_batch_BN']:
            for parameter_name,ps in [('original',old),('adapted',adapted)]:
                for buffer_name,bs in [('original',old),('adapted',adapted)]:
                    state={k:(ps[k] if k in params else bs[k]) for k in old};head.load_state_dict(state,strict=True);head.train(mode=='train_batch_BN')
                    values=[]
                    with torch.inference_mode():
                        for start in range(0,len(ids),12):
                            buffers={k:v.clone() for k,v in head.named_buffers()}
                            x=torch.from_numpy(np.array(features[cut+start:cut+start+12])).cuda();logp=head(x).log_softmax(1)
                            values.extend((-(torch.from_numpy(q[start:start+12]).cuda()*logp).sum(1)).cpu().tolist())
                            for k,v in head.named_buffers():v.copy_(buffers[k])
                    values=np.array(values);name=f'{mode}_{parameter_name}_params_{buffer_name}_BN';predictions[name]=values
                    for index,ce in zip(ids,values):per.append(dict(anchor=anchor,mode=mode,parameters=parameter_name,BN=buffer_name,image_index=index,ce=float(ce)))
                    summary.append(dict(anchor=anchor,mode=mode,parameters=parameter_name,BN=buffer_name,mean_ce=float(values.mean())))
        assert np.isclose(predictions['eval_original_params_original_BN'].mean(),ref['original_test_ce'],atol=1e-7)
        assert np.isclose(predictions['eval_adapted_params_adapted_BN'].mean(),ref['adapted_test_ce'],atol=1e-7)
        for p in ['original','adapted']:assert np.array_equal(predictions[f'train_batch_BN_{p}_params_original_BN'],predictions[f'train_batch_BN_{p}_params_adapted_BN'])
        rng=np.random.default_rng(11);bootstrap=rng.integers(0,len(ids),size=(200,len(ids)));contrasts=[]
        for mode in ['eval','train_batch_BN']:
            base=predictions[f'{mode}_original_params_original_BN']
            for p,b in [('adapted','original'),('original','adapted'),('adapted','adapted')]:
                delta=predictions[f'{mode}_{p}_params_{b}_BN']-base;lo,hi=np.quantile(delta[bootstrap].mean(1),[.025,.975]);contrasts.append(dict(mode=mode,parameters=p,BN=b,delta=float(delta.mean()),ci_low=float(lo),ci_high=float(hi)))
        csv_write(ROOT/anchor/'contrasts.csv',contrasts);print('BN_DECOMPOSITION',anchor,contrasts,flush=True)
    csv_write(ROOT/'per_image.csv',per);csv_write(ROOT/'summary.csv',summary)
    lines=['# 原图像域头参数与BN统计源分解','', '|锚点|前向模式|参数|BN缓冲|源测试CE|','|---|---|---|---|---:|']
    for r in summary:lines.append(f"|{r['anchor']}|{r['mode']}|{r['parameters']}|{r['BN']}|{r['mean_ce']:.6f}|")
    lines+=['','原/适应头在eval模式精确复现round22均值；train模式下仅替换BN运行缓冲不改变输出，逐图相等。所有特征、目标、图像及原适应结果均复用，没有重提取、参数更新或AP读取。','', '参数与缓冲的交叉组合为固定Student上的即时反事实，存在交互作用，不是独立训练因果。eval头拟合余地与真实train-mode域对抗训练不足不能直接等同；单纯增加BN运行统计更新不会改变train-mode训练前向或参数梯度，不据eval CE下降启动这种检测训练。C09头频次分支不扩步数/lr网格。']
    (ROOT/'诊断结果.md').write_text('\n'.join(lines)+'\n');write(ROOT/'completion.json',dict(complete=True,source_only=True,optimizer_updates=0,anchors=2,test_images_per_anchor=192,old_results_reproduced=True,BN_buffer_only_changes_train_mode_output=False,unseen_used=False))


if __name__=='__main__':main()
