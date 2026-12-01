"""Report source semantics and paired training-feature gradients for center displacement."""
import csv
import numpy as np
from common import ROOT,read,write,csv_write


def main():
    assert read(ROOT/'target_construction.json')['complete'];summary=[];deltas=[]
    for epoch in [26,27]:
        case=ROOT/f'epoch_{epoch:03d}';assert read(case/'completion.json')['complete']
        rows=list(csv.DictReader((case/'paired_gradients.csv').open()))
        for version in ['actual_fixed_center_q','transported_center_q','anchor_q25']:
            group=[r for r in rows if r['version']==version];assert len(group)==8
            summary.append(dict(source_epoch=epoch,version=version,batches=8,median_domain_detection_ratio=float(np.median([float(r['domain_detection_norm_ratio']) for r in group])),median_detection_cosine=float(np.median([float(r['domain_detection_cosine']) for r in group])),negative_cosine_batches=sum(float(r['domain_detection_cosine'])<0 for r in group),median_cosine_with_actual_gradient=float(np.median([float(r['cosine_with_cached_domain_gradient']) for r in group]))))
        for batch in range(8):
            a=next(r for r in rows if int(r['batch'])==batch and r['version']=='actual_fixed_center_q')
            for version in ['transported_center_q','anchor_q25']:
                b=next(r for r in rows if int(r['batch'])==batch and r['version']==version);deltas.append(dict(source_epoch=epoch,batch=batch,version=version,detection_cosine_delta=float(b['domain_detection_cosine'])-float(a['domain_detection_cosine']),domain_detection_ratio_delta=float(b['domain_detection_norm_ratio'])-float(a['domain_detection_norm_ratio'])))
    csv_write(ROOT/'gradient_summary.csv',summary);csv_write(ROOT/'paired_batch_gradient_deltas.csv',deltas)
    semantics=list(csv.DictReader((ROOT/'semantic_summary.csv').open()));geometry=list(csv.DictReader((ROOT/'geometry_and_targets.csv').open()))
    lines=['# 固定簇成员的中心坐标搬移源验证','', '仅复用25/26/27轮已有源特征/目标构造两状态反事实：c_t=c25+(当前固定簇成员均值−参考轮同组均值)。参考轮恰好还原中心，无K-means重拟合/EMA系数；country和类别不参与拟合。全源均值为固定主公式，另用既有probe train均值在held-out源划分检查敏感性，不据其选择另一公式。','', '|源轮|均值拟合|评价范围|目标|国家NMI|类别CMI/给定国家|国家CMI/给定类别|','|---|---|---|---|---:|---:|---:|']
    for r in semantics:lines.append(f"|{r['source_epoch']}|{r['fit']}|{r['evaluation_scope']}|{r['method']}|{float(r['country_NMI']):.6f}|{float(r['class_CMI_given_country']):.6f}|{float(r['country_CMI_given_class']):.6f}|")
    lines+=['', '|源轮|目标|域/检测范数比中位数|对检测余弦中位数|负余弦批次/8|','|---|---|---:|---:|---:|']
    for r in summary:lines.append(f"|{r['source_epoch']}|{r['version']}|{r['median_domain_detection_ratio']:.6f}|{r['median_detection_cosine']:.6f}|{r['negative_cosine_batches']}|")
    lines+=['', '配对图像语义区间见paired_association_changes.csv，固定每批梯度差见paired_batch_gradient_deltas.csv，几何/JS/熵见geometry_and_targets.csv。两个状态各96张原训练增强源图，Student与头train BN，单前向、目标detach、缓冲恢复，无优化器更新。', '', '保持旧硬簇意味着保留旧关联有结构性偏向，不能把country保留当作独立正确性证明；held-out源图也曾训练检测器。分类关联为代理，8个固定分组不是跨训练seed证据，feat3梯度不是参数空间因果。round30已经不支持BN统计为主因，不能据此启动BN冻结或校准。','', '仅当源语义/几何与两状态反馈共同支持具体问题时，再登记以C10为对照的单项中心坐标机制；当前没有检测收益结论、没有新正式AP，不按单代理/单批余弦强行训练，不扩搬移形式/中心率/日程网格，FAB保持。']
    (ROOT/'诊断结果.md').write_text('\n'.join(lines)+'\n');write(ROOT/'completion.json',dict(complete=True,source_only=True,source_states=[26,27],gradient_images_per_state=96,batches_per_state=8,reference_epoch=25,new_full_source_feature_extractions=0,source_gradient_batch_forwards=16,optimizer_updates=0,new_detection_training_jobs=0,formal_model_selection_changed=False,unseen_AP_read=False))
    print('CENTER_TRANSPORT_SOURCE_VALIDATION_COMPLETE',flush=True)


if __name__=='__main__':main()
