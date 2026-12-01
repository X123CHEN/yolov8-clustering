"""Paired source probes at the same detector epoch, without AP or model selection."""
import numpy as np
from pathlib import Path
from common import ROOT,read,write,csv_write


def recalls(cm):return np.diag(cm)/np.maximum(cm.sum(1),1)


def main():
    cfg=read(ROOT/'diagnosis_config.json');control=Path(cfg['direct_control_root']);case=cfg['new_case'];assert read(ROOT/'features'/case/'completion.json')['epoch']==28
    assert read(control/'features/C08/completion.json')['epoch']==28
    rows=[]
    for layer in [2,3]:
        for probe,k in [('roi_category',4),('roi_initial_domain',2),('image_initial_domain',2)]:
            name=f'feat{layer}_{probe}_test_predictions.npz'
            with np.load(control/'results/probes/C08'/name) as a,np.load(ROOT/'results/probes'/case/name) as b:
                truth=a['truth'];old=a['prediction'];new=b['prediction'];ids=a['image_index'];assert np.array_equal(truth,b['truth']) and np.array_equal(ids,b['image_index'])
            unique,inverse=np.unique(ids,return_inverse=True);cm_a=np.zeros((len(unique),k*k),dtype=np.int64);cm_b=cm_a.copy();np.add.at(cm_a,(inverse,truth*k+old),1);np.add.at(cm_b,(inverse,truth*k+new),1)
            before=recalls(cm_a.sum(0).reshape(k,k));after=recalls(cm_b.sum(0).reshape(k,k));rng=np.random.default_rng(11);deltas=[]
            for _ in range(200):
                w=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)));delta=recalls((w@cm_b).reshape(k,k))-recalls((w@cm_a).reshape(k,k));deltas.append(np.r_[delta.mean(),delta])
            low,high=np.quantile(deltas,[.025,.975],axis=0);before=np.r_[before.mean(),before];after=np.r_[after.mean(),after]
            for j,metric in enumerate(['balanced_accuracy']+(['D00','D10','D20','D40'] if k==4 else ['cluster0_recall','cluster1_recall'])):rows.append(dict(layer=layer,probe=probe,metric=metric,C08_epoch28=float(before[j]),C10_epoch28=float(after[j]),delta=float(after[j]-before[j]),ci_low=float(low[j]),ci_high=float(high[j]),samples=len(truth),images=len(unique),bootstrap=200))
    csv_write(ROOT/'paired_source_probes.csv',rows)
    lines=['# 同28轮检测EMA源探针对照','', '复用C08所选28轮的全部源特征/探针，仅新增提取C10第28轮EMA；C10该模型已接收q26/q27及第27—28轮反馈。两者相同训练轮数和固定源划分。正式C10仍选26轮，未补测替代权重未见AP。','', '|层|源类别BA差/C10−C08/百分点|配对95%区间/百分点|','|---|---:|---|']
    for r in rows:
        if r['probe']=='roi_category' and r['metric']=='balanced_accuracy':lines.append(f"|feat{r['layer']}|{100*r['delta']:+.6f}|[{100*r['ci_low']:+.6f},{100*r['ci_high']:+.6f}]|")
    lines+=['','该对照检查干预后的同轮次源表示，不是改变正式选权。探针held-out仅指源探针划分，检测器已见这些源训练图像；单seed、200次未校正多重比较的配对图像bootstrap。类别或域探针变化不能直接当检测收益，结合round29目标语义/源验证轨迹判断后续问题。']
    (ROOT/'诊断结果.md').write_text('\n'.join(lines)+'\n');write(ROOT/'completion.json',dict(complete=True,source_only=True,matched_epoch=28,new_source_feature_models=1,control_features_reused=True,formal_C10_selected_epoch=26,formal_model_selection_changed=False,AP_evaluations=0,unseen_AP_read=False))
    print('MATCHED_028_SOURCE_COMPLETE',flush=True)


if __name__=='__main__':main()
