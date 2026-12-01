"""Combine matched source probes and saved-target semantics without changing model selection."""
import csv
from pathlib import Path
from datetime import datetime
from common import ROOT,read,write


def main():
    sibling=ROOT.parent/'round29_assignment_semantic_trajectory_20261110';next_batch=ROOT.parent/'round30_backbone_BN_style_drift_20261110'
    assert read(ROOT/'completion.json')['complete'] and read(sibling/'completion.json')['complete']
    rows=list(csv.DictReader((ROOT/'paired_source_probes.csv').open()));category=[r for r in rows if r['probe']=='roi_category' and r['metric']=='balanced_accuracy']
    early=list(csv.DictReader((sibling/'early_paired_associations.csv').open()));windows=list(csv.DictReader((sibling/'source_validation_windows.csv').open()))
    facts=dict(matched_epoch=28,images_per_model=12742,ROI_probe_test_instances=5447,source_paired_images=2549,category_differences=[dict(layer=int(r['layer']),delta=float(r['delta']),ci_low=float(r['ci_low']),ci_high=float(r['ci_high'])) for r in category],clear_category_preservation_gain=False,source_validation_windows=windows,formal_C10_selected_epoch=26,formal_selected_weight_exposed_to_assignment_only_updates=False,unseen_AP_read=False)
    lines=['# 同轮次源表示与目标语义联合结论','', 'C08/C10同28轮检测EMA的12742张源图和27475个ROI对照完整完成。C08特征/探针复用，仅新增C10同轮次特征；正式C10仍选26轮且未经历新增赋值，未补测其他权重的未见AP。','', '## 已观察事实','', '|层|类别BA差/C10−C08/百分点|配对图像95%区间/百分点|','|---|---:|---|']
    for r in category:lines.append(f"|feat{r['layer']}|{100*float(r['delta']):+.6f}|[{100*float(r['ci_low']):+.6f},{100*float(r['ci_high']):+.6f}]|")
    lines+=['', '两层区间均跨0，未确认类别保护收益；初始域探针整体也未显示明确改变。q26相对共同q25的类别CMI/给定国家差-0.001599nat，区间[-0.002509,-0.000692]；q27该差回到-0.000035，区间[-0.001830,+0.001587]。q27国家NMI相对共同q25差-0.071313，控制类别组合的国家CMI差-0.056323；country仅为采集代理，不能认定域正确性变坏。','', 'C10实际q26/q27的国家NMI分别0.372816/0.293107，国家CMI/给定类别分别0.277193/0.215596；中心、输入图像、S0/T0保持。源验证27—35轮C10更低0/9轮、差中位数+0.002300；36—50轮更低10/15、差-0.002014；51—100轮更低5/50、差+0.017812，没有持续源优化优势。','', '## 解释与决策','', '当前证据不支持继续扩展赋值频次或中心日程。较新目标并未持续减少类别混杂或改善源检测优化；这不构成所有目标更新方法无效的证明，也不能把26轮正式AP视为干预后检测效应。同28轮源探针只是补足干预覆盖的源机制审计。','', '需要区分固定中心间域描述变化来自检测骨干可学习参数还是eval使用的BN运行统计。原图像判别器头的train BN分解不能回答这一问题。下一批round30复用实际W26/BN26、W27/BN27特征，只新增W26/BN27和W27/BN26交叉源提取，所有可学习参数（含BN affine）保持来自W轮，仅互换骨干运行缓冲。两种新反事实已在启动前确认空闲的GPU1/4独立启动，旧模型/缓存不修改。','', '若运行统计互换重现主要几何/语义变化，再登记中心拟合参考归一化的单项源验证；否则不启动骨干BN冻结/校准训练。当前未预设C11，不从country代理下降直接跳到独立Teacher、可靠性或均衡，也不改FAB。所有后续检测训练仍需100轮seed11、最低源验证检测loss选检测EMA和标准单视图七域，未见AP不参与训练选择。','', '## 解释边界','', '单seed、固定状态与固定探针协议；200次图像bootstrap为描述性区间，未校正多重比较。源探针图像为检测器已见的源训练图像；q argmax与country/类别关联不等于潜在域真值或有害梯度。实际q变化含参数与运行统计的相互作用，交叉前向不自动等于独立训练因果。','', '[同轮次探针](paired_source_probes.csv) · [目标语义轨迹](../round29_assignment_semantic_trajectory_20261110/semantic_trajectory.csv) · [后续骨干分解计划](../round30_backbone_BN_style_drift_20261110/实验计划.md)']
    (ROOT/'联合结论.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completion_analysis.json',dict(complete=True,source_only=True,completed=datetime.now().isoformat(),facts=facts,decision='close assignment frequency/grid extension; perform backbone weight/BN running-stat forward decomposition',next_batch=str(next_batch),new_detection_training_started=False,formal_model_selection_changed=False))
    write(sibling/'completion_analysis.json',dict(complete=True,source_only=True,joint_report=str(ROOT/'联合结论.md'),next_batch=str(next_batch),decision='no persistent source semantic or optimization advantage; isolate backbone parameter versus running-stat changes',unseen_AP_read=False))
    print('MATCHED_SOURCE_JOINT_ANALYSIS_RECORDED',flush=True)


if __name__=='__main__':main()
