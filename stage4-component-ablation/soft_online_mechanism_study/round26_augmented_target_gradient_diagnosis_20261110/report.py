"""Summarize shared-forward train-BN gradient target counterfactuals."""
import csv
import numpy as np
from common import ROOT,read,write,csv_write


def main():
    rows=[];deltas=[]
    for tag in ['C08','C09']:
        assert read(ROOT/tag/'completion.json')['complete']
        records=list(csv.DictReader((ROOT/tag/'paired_gradients.csv').open()))
        for version in ['actual_cached_q25','current_original_q','current_augmented_q']:
            group=[r for r in records if r['version']==version];assert len(group)==8
            rows.append(dict(experiment=tag,version=version,batches=8,median_norm_ratio=float(np.median([float(r['domain_detection_norm_ratio']) for r in group])),median_detection_cosine=float(np.median([float(r['domain_detection_cosine']) for r in group])),negative_detection_cosine_batches=sum(float(r['domain_detection_cosine'])<0 for r in group),median_cosine_with_cached_gradient=float(np.median([float(r['cosine_with_cached_domain_gradient']) for r in group]))))
        for batch in range(8):
            baseline=next(r for r in records if int(r['batch'])==batch and r['version']=='actual_cached_q25')
            for version in ['current_original_q','current_augmented_q']:
                changed=next(r for r in records if int(r['batch'])==batch and r['version']==version)
                deltas.append(dict(experiment=tag,batch=batch,version=version,detection_cosine_delta=float(changed['domain_detection_cosine'])-float(baseline['domain_detection_cosine']),norm_ratio_delta=float(changed['domain_detection_norm_ratio'])-float(baseline['domain_detection_norm_ratio'])))
    csv_write(ROOT/'summary.csv',rows);csv_write(ROOT/'paired_batch_deltas.csv',deltas)
    lines=['# 增强视图软目标同前向梯度源诊断','', 'C08/C09各96张源图、8批12张。实际训练增强、配对28轮Student与图像头使用train BN，每批局部缓冲恢复，所有反事实目标detach。首批eval背景软目标已复现round25，实际缓存及反事实来自相同图像/模型/固定中心/S0/T0。没有优化器更新。','', '|模型|目标|域/检测范数比中位数|对检测余弦中位数|负余弦批次/8|与缓存域梯度余弦中位数|','|---|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"|{r['experiment']}|{r['version']}|{r['median_norm_ratio']:.6f}|{r['median_detection_cosine']:.6f}|{r['negative_detection_cosine_batches']}|{r['median_cosine_with_cached_gradient']:.6f}|")
    lines+=['', 'paired_batch_deltas.csv保留每批变化，不把8个固定分组写成跨训练seed的稳定性结论。目标变化改变即时梯度，是否改善与检测方向的关系需逐模型和逐批判断；范数增减或CE降低均不单独定义成功。','', '固定新增强/图像分组不是历史真实批次；feat3梯度不等于参数空间；eval提取反事实目标与train特征并存，不代表实现了任何新训练机制。任何后续检测训练须单独登记直接对照、唯一改动、源依据和否定条件；不能把即时余弦或目标翻转直接当检测收益。FAB保持，不读取未见AP。']
    (ROOT/'诊断结果.md').write_text('\n'.join(lines)+'\n');write(ROOT/'completion.json',dict(complete=True,source_only=True,models=['C08','C09'],images_per_model=96,optimizer_updates=0,unseen_used=False,next='interpret source evidence and preregister a single mechanism only if supported; no automatic target or weight grid'))


if __name__=='__main__':main()
