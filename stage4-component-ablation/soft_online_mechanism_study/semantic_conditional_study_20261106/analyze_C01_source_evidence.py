"""Paired image-bootstrap comparisons of existing fixed source probe outputs."""
import numpy as np

from common import ROOT,CLASSES,read,write,csv_write
from report_semantics import table


def scores(cm):
    recall=np.diag(cm)/np.maximum(cm.sum(1),1)
    return np.r_[recall.mean(),recall]


def main():
    rows=[]
    for layer in [2,3]:
        for probe,classes in [('roi_category',4),('roi_initial_domain',2),('image_initial_domain',2)]:
            name=f'feat{layer}_{probe}_test_predictions.npz'
            with np.load(ROOT/'results/probes/M04'/name) as a,np.load(ROOT/'results/probes/C01'/name) as b:
                truth=a['truth'].copy();old=a['prediction'].copy();new=b['prediction'].copy();ids=a['image_index'].copy()
                assert np.array_equal(truth,b['truth']) and np.array_equal(ids,b['image_index'])
            unique,inverse=np.unique(ids,return_inverse=True)
            old_cm=np.zeros((len(unique),classes*classes),dtype=np.int64);new_cm=old_cm.copy()
            np.add.at(old_cm,(inverse,truth*classes+old),1)
            np.add.at(new_cm,(inverse,truth*classes+new),1)
            before=scores(old_cm.sum(0).reshape(classes,classes));after=scores(new_cm.sum(0).reshape(classes,classes))
            rng=np.random.default_rng(11);boot=[]
            for _ in range(200):
                weights=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)))
                boot.append(scores((weights@new_cm).reshape(classes,classes))-scores((weights@old_cm).reshape(classes,classes)))
            low,high=np.quantile(boot,[.025,.975],axis=0)
            names=['balanced_accuracy']+(CLASSES if classes==4 else ['cluster0_recall','cluster1_recall'])
            for index,metric in enumerate(names):
                rows.append(dict(layer=layer,probe=probe,metric=metric,M04=float(before[index]),C01=float(after[index]),
                    delta=float(after[index]-before[index]),delta_ci_low=float(low[index]),delta_ci_high=float(high[index]),
                    samples=len(truth),images=len(unique),seed=11,paired_image_bootstrap_repeats=200))
    csv_write(ROOT/'paired_source_probe_comparison.csv',rows)
    parts=['# C01与M04的配对源探针对照','',
        '直接读取已有固定探针的相同源训练图像held-out预测，按图像共同bootstrap200次、seed11。'
        '初始域标签跨模型完全相同；每个bootstrap对两模型使用同一图像权重。无新增特征提取、模型训练或未见域数据。','',
        table(['层','探针','指标','M04/%','C01/%','差/百分点','配对95%区间/百分点'],
            [[r['layer'],r['probe'],r['metric'],f"{100*r['M04']:.4f}",f"{100*r['C01']:.4f}",f"{100*r['delta']:+.4f}",
              f"[{100*r['delta_ci_low']:+.4f},{100*r['delta_ci_high']:+.4f}]"] for r in rows]),'',
        '类别输入敏感性诊断确认条件信息会影响输出，但这里的类别可解码性没有支持保护收益。'
        'C01同时增加ROI约束与类别输入，匹配的无条件ROI训练对照仍是区分两者作用所必需的单机制验证。'
        '该决策依据源数据和机制可识别性，不使用七域/未见域AP选择方向或调整权重。','',
        '区间为描述性图像bootstrap，没有多重比较校正。检测器训练已使用这些源图像，held-out仅属于探针划分；'
        '探针容量固定且仅在train拟合，不把域可解码性下降当作泛化或因果证明。','']
    (ROOT/'paired_source_probe_comparison.md').write_text('\n'.join(parts))
    write(ROOT/'paired_source_probe_completion.json',dict(complete=True,source_only=True,new_gpu_jobs=0,
        matched_truth_and_image_order=True,bootstrap_repeats=200,rows=len(rows),report=str(ROOT/'paired_source_probe_comparison.md')))
    print('PAIRED_SOURCE_PROBES_COMPLETE',len(rows),flush=True)


if __name__=='__main__':main()
