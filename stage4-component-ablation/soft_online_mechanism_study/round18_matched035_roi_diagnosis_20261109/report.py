"""Report the matched epoch035 source result without reading detector test AP."""
import csv
from common import ROOT,read,write


def main():
    state=read(ROOT/'preonset_matching.json');head=read(ROOT/'head_analysis_complete.json');probe=read(ROOT/'paired_category_probe.json')
    assert state['baseline_reusable'] and head['complete']
    rows=list(csv.DictReader((ROOT/'head_tracking_comparison.csv').open()));effects=list(csv.DictReader((ROOT/'paired_ce_effects.csv').open()))
    lines=['# 同35轮ROI同步复核结果','',
        'C05/C07第25轮Student、EMA、ROI头/优化器、RNG、目标及global step逐项一致；已复用round16基线F25/H25。第35轮刷新前，两组实际目标均为同一个25轮q，源图像/ROI顺序完全一致。新提取只覆盖两个35轮状态，未重提best或25轮。','',
        '|实验|35轮原头CE|同目标类别先验CE|固定表示适应20轮后CE|适应减原头|','|---|---|---|---|---|']
    for r in rows:lines.append('|'+r['experiment']+'|'+ '|'.join(f"{float(r[k]):.6f}" for k in ['original_test_ce','class_prior_test_ce','adapted_test_ce','adapted_minus_original'])+'|')
    lines+=['','|固定配对比较|CE变化|图像bootstrap95%区间|','|---|---|---|']
    for r in effects:lines.append(f"|{r['comparison']}|{float(r['delta_ce']):+.6f}|[{float(r['ci_low']):+.6f},{float(r['ci_high']):+.6f}]|")
    lines+=['',f"同35轮Student类别探针BA：C05={100*probe['C05_ba']:.6f}%，C07={100*probe['C07_ba']:.6f}%；配对差{100*probe['delta_ba']:+.6f}pp，95%区间[{100*probe['delta_ci'][0]:+.6f},{100*probe['delta_ci'][1]:+.6f}]pp。区间跨0，未确认类别改善或下降。",'',
        '## 判读与接续','',
        'C07在所选早期模型上原头CE较低的表现，没有延续为35轮的同步优势：同目标/同轮次下原头CE更高，固定表示后的适应余地也更大。固定H25的表示变化使CE上升更大，而同期头更新抵消幅度相近。当前证据不支持全程同步改善，不扩GRL斜率、启用日程或头优化网格。','',
        '35轮反馈诊断不用于解释28/29轮best检测结果；CE和探针不能替代检测收益，源图像已被检测器和原头训练见过。配对区间为200次按图像bootstrap，未作多重比较校正。Student更新为0，头适应仅是诊断，不改变正式权重。','',
        '下一项为独立round19域描述来源分析，已经完成T02/M04全图/GT前景/背景的同前向提取。由其源证据决定是否进入单项域描述训练；新C08尚未预设，不使用未见AP选择参数。FAB保持原实现。']
    (ROOT/'诊断结果.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completion.json',dict(complete=True,source_only=True,epoch=35,target_epoch=25,preonset_matched=True,targets_equal=True,source_images=12742,source_rois=27475,probe_test_images=2549,bootstrap_repeats=200,student_updates=0,head_adaptation_is_diagnostic=True,global_synchronization_improvement_supported=False,decision='Close ROI schedule/head expansion; await independent D19 domain-description evidence',report=str(ROOT/'诊断结果.md')))
    print('MATCHED035_DIAGNOSIS_REPORTED',flush=True)


if __name__=='__main__':main()
