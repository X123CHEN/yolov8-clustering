"""Report the source forward counterfactuals for backbone weights and running statistics."""
from pathlib import Path
import numpy as np
from common import ROOT,read,write,csv_write
from semantic_metrics import metrics,js


def main():
    cfg=read(ROOT/'diagnosis_config.json');labels=read(cfg['semantic_labels']);country=np.asarray(labels['country_indices']);pattern=np.asarray(labels['class_presence_patterns']);n=len(country);assert n==12742 and len(pattern)==n
    def counts(hard,w=None):return np.bincount((country*16+pattern)*2+hard,weights=w,minlength=3*16*2).reshape(3,16,2)
    cases={}
    for epoch in [26,27]:
        with np.load(cfg['actual_targets'][str(epoch)]) as c:q=c['soft'].astype(np.float64)
        cases[f'W{epoch}_BN{epoch}']=dict(q=q,features=np.load(cfg['actual_source_features'][str(epoch)]),kind='saved_actual')
    for case in cfg['cross_cases']:
        assert read(ROOT/case/'completion.json')['complete']
        with np.load(ROOT/case/'diagnostic_targets.npz') as c:q=c['soft'].astype(np.float64)
        cases[case]=dict(q=q,features=np.load(ROOT/case/'normalized_source_features.npy'),kind='new_cross')
    summaries=[]
    for name,case in cases.items():
        q=case['q'];assert q.shape==(n,2) and case['features'].shape==(n,256)
        summaries.append(dict(case=name,kind=case['kind'],images=n,entropy=float(-(q*np.log(np.maximum(q,1e-30))).sum(1).mean()),cluster0=int((q.argmax(1)==0).sum()),cluster1=int((q.argmax(1)==1).sum()),**metrics(counts(q.argmax(1)))))
    pairs=[('W26_BN26','W27_BN27','actual_change'),('W26_BN26','W26_BN27','BN_change_at_W26'),('W26_BN26','W27_BN26','weights_change_at_BN26'),('W26_BN27','W27_BN27','weights_change_at_BN27'),('W27_BN26','W27_BN27','BN_change_at_W27')]
    differences=[];geometric=[];rng=np.random.default_rng(11);weights=rng.multinomial(n,np.full(n,1/n),size=200)
    for a,b,label in pairs:
        qa=cases[a]['q'];qb=cases[b]['q'];ha=qa.argmax(1);hb=qb.argmax(1);ma=metrics(counts(ha));mb=metrics(counts(hb));bootstrap={k:[] for k in ma}
        for w in weights:
            ba=metrics(counts(ha,w));bb=metrics(counts(hb,w))
            for k in ma:bootstrap[k].append(bb[k]-ba[k])
        for k in ma:
            lo,hi=np.quantile(bootstrap[k],[.025,.975]);differences.append(dict(comparison=label,before=a,after=b,metric=k,before_value=ma[k],after_value=mb[k],delta=mb[k]-ma[k],ci_low=float(lo),ci_high=float(hi),bootstrap=200))
        geometric.append(dict(comparison=label,before=a,after=b,mean_JS=float(js(qa,qb).mean()),mean_soft_L1=float(np.abs(qb-qa).sum(1).mean()),argmax_change_rate=float(np.mean(ha!=hb)),mean_standardized_feature_RMS=float(np.sqrt(np.square(cases[b]['features']-cases[a]['features']).mean(1)).mean())))
    csv_write(ROOT/'case_summary.csv',summaries);csv_write(ROOT/'paired_association_changes.csv',differences);csv_write(ROOT/'geometry_and_targets.csv',geometric)
    lines=['# 骨干权重与BN运行统计的域描述分解','', '实际W26/BN26、W27/BN27全源特征和目标直接复用。仅新增两种交叉组合，各12742张同序源图，所有可学习参数（包括BN affine）来自W轮，仅骨干运行缓冲来自BN轮；固定原S0/25轮中心/T0。没有优化器更新或正式权重/目标修改。','', '|组合|来源|国家NMI|类别组合NMI|类别CMI/给定国家|国家CMI/给定类别|目标熵|','|---|---|---:|---:|---:|---:|---:|']
    for r in summaries:lines.append(f"|{r['case']}|{r['kind']}|{r['country_NMI']:.6f}|{r['class_pattern_NMI']:.6f}|{r['class_CMI_given_country']:.6f}|{r['country_CMI_given_class']:.6f}|{r['entropy']:.6f}|")
    lines+=['', '|变化|平均目标JS|平均软目标L1|argmax变化/%|标准化特征RMS均值|','|---|---:|---:|---:|---:|']
    for r in geometric:lines.append(f"|{r['comparison']}|{r['mean_JS']:.6f}|{r['mean_soft_L1']:.6f}|{100*r['argmax_change_rate']:.3f}|{r['mean_standardized_feature_RMS']:.6f}|")
    lines+=['', 'paired_association_changes.csv保留两种变更顺序下的指标差及200次配对图像bootstrap。交叉前向中的参数与运行统计存在相互作用；不把非线性JS或关联差强行分成可相加的训练因果百分比。country是采集代理，不能作为潜在域正确性真值，单状态/单seed且区间未校正多重比较。','', '这是eval骨干域描述反事实，区别于判别器头train BN结论；不改检测训练的BN或正式选权。若统计互换能够重现主要变化，再登记中心拟合参考归一化的单项源验证；否则不启动骨干BN冻结/校准训练。当前不预设C11，不因代理变化直接启用Teacher/可靠性或扩频次网格，FAB保持。']
    (ROOT/'诊断结果.md').write_text('\n'.join(lines)+'\n');write(ROOT/'completion.json',dict(complete=True,source_only=True,images_per_case=n,saved_actual_cases_reused=2,new_cross_case_extractions=2,optimizer_updates=0,formal_weights_or_targets_changed=False,unseen_AP_read=False,bootstrap=200,seed=11))
    print('BACKBONE_BN_DECOMPOSITION_COMPLETE',flush=True)


if __name__=='__main__':main()
