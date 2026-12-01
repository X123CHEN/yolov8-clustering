"""Render source-only semantic and FAB label-relation audits."""
import csv

import numpy as np

from common import ROOT, CLASSES, csv_write, read, write


def table(header, rows):
    return '\n'.join(['| '+' | '.join(header)+' |','|'+'|'.join(['---']*len(header))+'|']+
        ['| '+' | '.join(map(str,row))+' |' for row in rows])


def main():
    assoc=list(csv.DictReader((ROOT/'results/conditional_associations.csv').open()))
    country=list(csv.DictReader((ROOT/'results/country_cluster.csv').open()))
    classes=list(csv.DictReader((ROOT/'results/class_cluster.csv').open()))
    selected=[r for r in assoc if r['active_at_best']=='True' and r['analysis']=='class_presence_given_country']
    metric_rows=[]
    for r in selected:
        tag,e=r['experiment'],r['epoch']
        other=next(x for x in assoc if x['experiment']==tag and x['epoch']==e and x['analysis']=='country_given_class_presence')
        a=np.array([[int(next(x['count'] for x in classes if x['experiment']==tag and x['epoch']==e and
            x['level']=='instances' and x['cluster']==str(k) and x['disease']==c)) for c in CLASSES] for k in range(2)],float)
        p=a/a.sum();px=p.sum(1);py=p.sum(0);m=p>0
        mi=float((p[m]*np.log((p/np.maximum(px[:,None]*py[None,:],1e-30))[m])).sum())
        hx=float(-(px*np.log(np.maximum(px,1e-30))).sum());hy=float(-(py*np.log(np.maximum(py,1e-30))).sum())
        metric_rows.append(dict(experiment=tag,epoch=int(e),country_nmi=float(r['country_nmi']),
            image_presence_nmi=float(r['multilabel_presence_nmi']),instance_class_nmi=2*mi/(hx+hy),
            class_given_country_cmi=float(r['cmi_nats']),country_given_class_cmi=float(other['cmi_nats']),
            class_given_country_p=float(r['p_permutation']),country_given_class_p=float(other['p_permutation'])))
    csv_write(ROOT/'results/selected_semantic_summary.csv',metric_rows)
    parts=['# 潜在域语义审计','',
        '## 已观察事实','',
        '仅分析源训练12742张及其原标注。标签/距离来自各实验实际缓存，按初始簇编号对齐；'
        '表中采用所选best检测EMA实际使用的最近一次刷新目标。初始、各刷新和最终版本分别保存，不将第100轮状态冒充早期状态。','',
        table(['实验/目标轮','国家NMI','图像多标签向量NMI','实例类别NMI','I(类别向量;簇|国家)','I(国家;簇|类别向量)'],
            [[f"{r['experiment']}/{r['epoch']}"]+[f'{r[k]:.6f}' for k in ['country_nmi','image_presence_nmi','instance_class_nmi','class_given_country_cmi','country_given_class_cmi']] for r in metric_rows]),'',
        '条件互信息单位为nats。两种主要条件检验均p=0.005，为199次置换能分辨的下限，不能解读为p=0。'
        '控制实例数分箱(每类0/1/2/≥3)后国家/簇关联仍存在，完整数值与稀疏分层数见conditional_associations.csv。'
        '显著性不等于效应很大；类别残余关联较弱，不能据此认定Cluster主要编码病害类别。','']
    for r in selected:
        tag,e=r['experiment'],r['epoch']
        parts += [f'## {tag}：目标缓存第{e}轮','',
            table(['国家','Cluster0','Cluster1','国家内Cluster0/%'],
                [[name]+[next(x['count'] for x in country if x['experiment']==tag and x['epoch']==e and x['country']==name and x['cluster']==str(k)) for k in range(2)]+[
                f"{100*float(next(x['fraction_within_country'] for x in country if x['experiment']==tag and x['epoch']==e and x['country']==name and x['cluster']=='0')):.2f}"] for name in ['India','Japan','United_States']]),'']
        for level,title in [('image_presence','图像级类别出现：允许一图多类'),('instances','实例级标注框数量')]:
            parts += [title,'',table(['类别','Cluster0','Cluster1','该类落在Cluster0/%'],
                [[c]+[next(x['count'] for x in classes if x['experiment']==tag and x['epoch']==e and x['level']==level and x['disease']==c and x['cluster']==str(k)) for k in range(2)]+[
                f"{100*float(next(x['fraction_class_in_cluster'] for x in classes if x['experiment']==tag and x['epoch']==e and x['level']==level and x['disease']==c and x['cluster']=='0')):.2f}"] for c in CLASSES]),'']
    parts += ['## 代表图像的可见差异','',
        '已查看T02初始与M04第25轮两个簇的近中心、高熵、远中心各20张，共12张拼图/240个展示位置；'
        '每张图片的来源、国家、类别出现、实例数、软概率与两中心距离均在索引中。'
        '全部版本的拼图与索引见[代表图像页面](representatives.html)。','',
        '- 近中心Cluster0多为日本住宅/乡村街道，可见白色道路标线、较窄路面、建筑/绿植/电线背景；Cluster1多为美国宽道路和印度车载场景，可见不同视角、车头、天空/建筑占比及部分街景水印。',
        '- 两簇近中心图像均含多种病害，未呈现某簇只对应一种病害；M04首次刷新后近中心场景差异仍明显。',
        '- 高熵样本混合多个国家、道路宽度、光照、阴影和背景，符合两中心之间过渡场景的描述，不能等同错误样本。',
        '- 远中心样本包含低头近距离路面/坑洞、密集裂缝、墙体或隧道等特殊构图；部分最大归属概率仍很高，说明相对距离置信度不是绝对支持度。',
        '- 光照、纹理、拍摄视角和背景同时变化，当前视觉审阅不能将其中一个因素认定为唯一聚类原因；压缩与清晰度未作独立量化。','',
        '![T02 Cluster0近中心](results/representatives/T02/epoch_000/c0_near_center.jpg)','',
        '![T02 Cluster1近中心](results/representatives/T02/epoch_000/c1_near_center.jpg)','',
        '![M04 Cluster0远中心](results/representatives/M04/epoch_025/c0_far_center.jpg)','',
        '![M04 Cluster1远中心](results/representatives/M04/epoch_025/c1_far_center.jpg)','',
        '## 合理解释','',
        '现有K=2划分具有可见的采集场景/国家关联，并混入病害构成与拍摄尺度因素。'
        '控制类别构成后国家关联仍明显，控制国家后类别残余关联也存在，支持“混合因素”解释，'
        '不支持直接把簇称为纯病害类别或可靠风格真值。Online首次刷新提高了国家关联，但这不是语义价值或检测收益改善的证明。','',
        '## 待验证假设与否定条件','',
        '类别条件对齐仍需ROI层面证据。若相同类别下域差异没有类别依赖，或差异完全来自样本/尺度构成，'
        '不因本报告置换显著就启动条件对抗。冻结特征探针只能说明可解码性，不证明域对抗导致类别信息损伤。','',
        '## 限制','',
        'T25实际域训练使用硬标签，代表图像的软概率仅为保存距离的诊断归属。类别交叉表保留原标注框；ROI特征分析另排除1个面积非正框，两个口径分别记录。','',
        '图像类别为多标签；实例NMI按框计权，同图实例相关，不能把框数量当独立图像样本量。'
        '条件置换以图像为单位，在国家/类别构成层内置换簇标签。多轮结果相关，p值仅作探索性描述；'
        '历史刷新模型缺失，缓存中的几何与标签可直接分析，无法恢复当时完整特征或人工真值域。','']
    (ROOT/'latent_domain_semantic_audit.md').write_text('\n'.join(parts))
    relations=list(csv.DictReader((ROOT/'results/fab_label_relations.csv').open()))
    out=['# FAB与Online目标一致性审计','',
        '## 实现事实','',
        '原训练调用domain_triplet(outputs, targets, domains, 2)，domains来自初始硬域；K-way域对抗使用cache中的刷新目标。'
        'FAB在feat3与feat2的GT框均值特征上按病害类别做batch-hard triplet，跨域池margin0.5，域内池margin0.1、系数0.1，FAB总权重0.3。','',
        'K=2跨域池包含两个域的全部实例，且不重复全局池；只要两域均在batch中存在，改变域编号不改变该跨域池的实例集合。'
        '域内池划分会随域关系变化；这不等于两个损失对某样本必然产生反向梯度。','',
        '## 可由缓存确定的关系变化','',
        '完整逐刷新表见results/fab_label_relations.csv。对每类源训练实例，计算跨图像同类候选对的域关系变化：'
        'K=2编号先对齐；若两个图像恰有一个改变域标签，则该对的同域/异域关系改变。'
        '使用两组实例数乘积精确计数，分母排除同图实例对；不随机估算、不声称这些对实际进入训练batch或被挖掘。','',
        table(['实验/轮次','初始标签ARI','标签变化/%','D00候选对变化/%','D10/%','D20/%','D40/%'],
            [[f"{r['experiment']}/{r['epoch']}",f"{float(r['ari_initial']):.4f}",f"{100*float(r['aligned_label_change']):.2f}"]+[
                f"{100*float(next(x['changed_pair_fraction'] for x in relations if x['experiment']==r['experiment'] and x['epoch']==r['epoch'] and x['disease']==c)):.2f}" for c in CLASSES]
             for r in relations if r['disease']=='D00' and r['experiment']!='T02']),'',
        '## 缺失项与结论边界','',
        '未保存历史刷新前后完整Student/EMA/判别器，以及当时数据增强后实例、批次挖掘对与triplet索引。'
        '不能重建实际triplet变更率、当时FAB梯度或FAB/域对抗冲突。'
        '已有标签缓存支持“潜在域关系与FAB固定分组发生分离”，不支持“FAB已被证明有害”。本轮不修改FAB。'
        '若开展新的Online训练，将额外保存刷新前后模型/缓存与必要样本级审计记录。','']
    (ROOT/'fab_online_consistency_audit.md').write_text('\n'.join(out))
    completion=read(ROOT/'semantic_completion.json')
    completion['visual_review']='T02 epoch0 and M04 epoch25, all 6 sheets each, 240 image positions'
    write(ROOT/'semantic_completion.json',completion)
    print('Semantic report and FAB cache-relation report complete.')


if __name__=='__main__': main()
