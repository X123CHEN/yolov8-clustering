"""Interpret the source weight/BN forward decomposition and record the next finite test."""
import csv
from datetime import datetime
from common import ROOT,read,write


def main():
    assert read(ROOT/'completion.json')['complete']
    geometric={r['comparison']:r for r in csv.DictReader((ROOT/'geometry_and_targets.csv').open())};semantic={r['case']:r for r in csv.DictReader((ROOT/'case_summary.csv').open())}
    assert float(geometric['weights_change_at_BN26']['mean_JS'])>float(geometric['BN_change_at_W26']['mean_JS'])
    assert float(geometric['weights_change_at_BN27']['mean_JS'])>float(geometric['BN_change_at_W27']['mean_JS'])
    next_batch=ROOT.parent/'round31_fixed_membership_center_transport_20261110'
    lines=['# 骨干权重与BN分解的接续结论','', '## 已观察事实','', '实际26→27的平均目标JS为0.011735；W26不变仅换BN27时为0.002064；BN26不变仅换W27时为0.013186。另一顺序下，仅换权重的JS为0.007911，仅换BN为0.002787。两种顺序下权重变化均带来更大的目标变化，存在相互作用，不能把JS比值当作可相加的因果贡献比例。','', '国家NMI：实际W26/BN26为0.372816，W27/BN27为0.293107；仅换BN为0.376464，仅换权重且保留旧BN为0.278679。固定W27时更新BN26→27使NMI增加0.014428，配对95%区间[0.006847,0.019936]；保留旧BN没有保留该代理关联。country仍是采集条件代理，不能将关联增减写成检测或域正确性收益。','', '## 解释与否定条件','', 'BN运行统计为主要漂移来源的接续条件未满足；不启动参考BN冻结/校准检测训练。当前证据支持：可学习参数变化引起的域描述坐标移动是本对源状态的主要前向变化来源。该结论只针对两个状态、固定中心/S0/T0和当前特征，不能推出独立Teacher必然有效。','', 'round28同28轮源类别探针区间跨0、round29源验证无持续优势，赋值频次分支继续收束；不改变C10正式26轮选权或补测其他权重未见AP，FAB保持。','', '## 下一项有限源验证','', 'round31只复用25/26/27轮已有特征与25轮原硬簇，检验固定簇成员的中心均值位移搬移：c_t[k]=c25[k]+(mean(z_t[h25=k])−mean(z25[h25=k]))。固定S0/T0，没有新聚类或EMA系数，不用country/类别拟合；参考轮精确恢复原中心。另按固定probe train估计位移，在held-out源划分检查敏感性，不据此选择另一公式。','', '先CPU构造两状态目标和语义/几何对照，再用实际26/27轮配对Student/头，在原训练增强与train BN的单前向中比较实际q/搬移q/q25的检测梯度关系，目标detach、缓冲恢复、无优化器更新。保留旧簇关联存在结构性偏向，国家关联保留不足以支持训练；需两状态反馈与源语义/几何共同支持，才登记以C10为对照的单项检测机制。证据不足则停止候选，不扩搬移形式、中心率或频次网格。当前C11未预设。','', '[原始目标几何](geometry_and_targets.csv) · [配对语义变化](paired_association_changes.csv) · [中心搬移源验证计划](../round31_fixed_membership_center_transport_20261110/实验计划.md)']
    (ROOT/'接续结论.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completion_analysis.json',dict(complete=True,source_only=True,completed=datetime.now().isoformat(),BN_dominance_condition_met=False,BN_reference_freeze_training_registered=False,weight_change_reproduces_primary_forward_target_shift_in_both_orders=True,no_additive_causal_percentages=True,independent_teacher_registered=False,next_batch=str(next_batch),next_question='fixed-membership prototype coordinate displacement; source-only validation before any detection training',new_detection_training_jobs=0,unseen_AP_read=False))
    print('BACKBONE_BN_SOURCE_DECISION_RECORDED',flush=True)


if __name__=='__main__':main()
