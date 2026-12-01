"""Report completed frozen-feature probes and their limits."""
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, CLASSES, read, write, csv_write
from report_semantics import table


def main():
    summary=[];distribution=[]
    tags=read(ROOT/'study_config.json')['roi_experiments']
    for tag in tags:
        out=ROOT/'results/probes'/tag
        assert (out/'completion.json').exists(),tag
        summary.extend(list(csv.DictReader((out/'summary.csv').open())))
        distribution.extend(list(csv.DictReader((out/'conditional_distributions.csv').open())))
    csv_write(ROOT/'results/probe_summary.csv',summary)
    csv_write(ROOT/'results/conditional_distributions.csv',distribution)
    parts=['# 类别条件特征与线性探针','',
        '## 数据与固定协议','',
        '四模型均使用各自最低源验证检测loss所选检测EMA，在相同源训练12742张图像提取backbone feat2(256×40×40)、feat3(512×20×20)。'
        '预处理RGB/BICUBIC直接640缩放、/255、无增强；GT框在特征格点均值池化，与保留实现pooled_objects的float32 xywh及floor/ceil规则一致。'
        '共27475个有效ROI，排除1个裁剪后面积非正标注框。','',
        '统一按图像ID、国家分层seed11划分7644/2549/2549张train/validation/test；同图ROI不跨划分。'
        '图像特征为通道均值/标准差，ROI为通道均值；StandardScaler仅在train拟合。'
        '线性LogisticRegression，C=1、balanced类权重、max_iter=1000，不搜索、不按validation/test选参数。'
        '全部置信区间为200次图像分组bootstrap的百分位区间。','',
        '冻结检测器本身曾用全部源训练图像训练，这里“test”仅是探针未拟合的源图像，不是独立检测泛化测试。'
        'T02/M04的Online和温度机制不同；T25还有硬目标与EMA等差异，不能将特征差异归因于单一因素。'
        'T05为同对抗强度Hard Fixed辅助对照，没有在线缓存，其域标签直接来自保留的初始owners。','',
        '## 类别探针：未观察到M04相对T02整体类别可解码性下降','',
        table(['模型','层','ROI类别macro-F1','balanced accuracy','BA 95%区间'],
            [[r['experiment'],r['feature_layer'],f"{float(r['macro_f1']):.4f}",f"{float(r['balanced_accuracy']):.4f}",
              f"[{float(r['balanced_accuracy_ci_low']):.4f}, {float(r['balanced_accuracy_ci_high']):.4f}]"]
             for r in summary if r['split']=='test' and r['probe'].endswith('_roi_category')]),'',
        '不能据相近分数证明对抗无害，也不能声称M04已损伤类别信息。混淆矩阵、类别数量、validation和test预测均保存在results/probes/<模型>/。','',
        '## 域探针：共同初始标签与各模型实际目标分开比较','',
        table(['模型','层','任务','域BA','95%区间'],
            [[r['experiment'],r['feature_layer'],r['probe'].split('_',1)[1],f"{float(r['balanced_accuracy']):.4f}",
              f"[{float(r['balanced_accuracy_ci_low']):.4f}, {float(r['balanced_accuracy_ci_high']):.4f}]"]
             for r in summary if r['split']=='test' and r['probe'].split('_',1)[1] in ['image_initial_domain','image_own_domain','roi_initial_domain','roi_own_domain']]),'',
        'initial标签跨模型相同，own标签取各自best使用的最近刷新硬标签；own标签不同，不能跨模型把其分数排序当作域信息消除程度。'
        '域BA下降也不能当作七域检测提升。','',
        '## 同类别ROI中的域差异','',
        table(['模型','层','类别','测试簇0/簇1 ROI','中心RMS距离','投影SMD及95%区间','投影直方图重叠'],
            [[r['experiment'],r['feature_layer'],r['disease'],f"{r['test_instances_cluster0']}/{r['test_instances_cluster1']}",
              f"{float(r['centroid_rms_distance']):.4f}",
              f"{float(r['projected_standardized_mean_difference']):.3f} [{float(r['projected_smd_ci_low']):.3f}, {float(r['projected_smd_ci_high']):.3f}]",
              f"{float(r['projected_histogram_overlap']):.3f}"] for r in distribution if r['feature_layer']=='3']),'',
        '投影方向由同类别train两簇中心差确定；32个区间边界仅用train拟合，首尾扩展至无穷。'
        '重叠只是一维固定投影上的描述，不代表完整高维分布重叠率。feat2及每个cluster内四类可分性见完整CSV与探针结果。','']
    directions=list(csv.DictReader((ROOT/'results/conditional_direction_cosines.csv').open()))
    parts += ['## 类别间域偏移方向','',
        table(['模型','类别对','测试方向余弦','图像bootstrap 95%区间'],
            [[r['experiment'],r['class_a']+'/'+r['class_b'],f"{float(r['test_direction_cosine']):.3f}",
              f"[{float(r['ci_low']):.3f}, {float(r['ci_high']):.3f}]"] for r in directions]),'',
        '方向是同类别标准化ROI中心的Cluster1−Cluster0，不是域对抗梯度。'
        '两主模型的类别间方向并不平行，提示域偏移具有类别依赖；国家组成、目标尺度和实例分布仍可能参与该现象。','',
        '## 合理解释、待验证假设与否定条件','',
        '同类别ROI仍能解码潜在域，且域偏移方向因病害类别而异，支持把实例级类别条件域约束作为一次最小检验。'
        '这不证明图像级对抗已损害类别，也不保证条件对抗能提高检测。'
        '若唯一机制训练不能改善既定源验证选权下的七域目标，或类别探针/类别检测明显恶化，就不把它记作有效改进，亦不据此展开权重网格。','']
    (ROOT/'conditional_feature_analysis.md').write_text('\n'.join(parts))
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for ax,tag in zip(axes,['T02','M04']):
        rows=[r for r in distribution if r['experiment']==tag and r['feature_layer']=='3']
        means=np.array([float(r['projected_standardized_mean_difference']) for r in rows])
        low=np.array([float(r['projected_smd_ci_low']) for r in rows]);high=np.array([float(r['projected_smd_ci_high']) for r in rows])
        ax.errorbar(CLASSES,means,yerr=[means-low,high-means],fmt='o',capsize=4)
        ax.set(title=tag,ylabel='Same-class projected domain shift (SMD)');ax.grid(alpha=.2)
    fig.savefig(ROOT/'results/conditional_shift.png',dpi=160);plt.close(fig)
    write(ROOT/'feature_analysis_completion.json',dict(experiments=tags,all_complete=True,source_only=True,
        matched_images=12742,matched_rois=27475,probe_hyperparameter_search=False,
        full_summary=str(ROOT/'results/probe_summary.csv')))
    print('Four-model conditional feature report complete.')


if __name__=='__main__':main()
