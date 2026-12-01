"""Append the fixed head-adaptation evidence to the frozen-feature report."""
from common import ROOT,read,write


def main():
    results=[read(ROOT/a/'head_tracking/completion.json') for a in ['refresh025_before','selected_best']]
    assert all(r['complete'] and r['head_epochs']==20 and r['student_updates']==0 for r in results)
    marker='## 冻结Student后的ROI头适应'
    report=ROOT/'诊断结果.md';base=report.read_text().split(marker)[0].rstrip()
    lines=[marker,'','从对应头及Adam状态出发，仅在7644张probe-train图像的固定特征上适应20轮，每批12图、原lr和原损失权重，共12740次头更新。末轮固定，不按test选轮数。','',
        '|状态|原头CE|仅类别先验CE|适应后CE|适应后减原头95%区间|适应后类内置换CE增量|','|---|---|---|---|---|---|']
    for r in results:lines.append('|'+ '|'.join([r['anchor'],f"{r['original_test_ce']:.6f}",f"{r['class_prior_test_ce']:.6f}",f"{r['adapted_test_ce']:.6f}",str([round(x,6) for x in r['adapted_minus_original_ci']]),f"{r['adapted_within_class_shuffle_ce_delta']:+.6f}"])+ '|')
    if all(r['supports_adaptation_headroom'] for r in results):
        lines+=['','两个时点的适应后CE均低于原头与仅类别先验，图像bootstrap差值区间均低于0；适应后类内置换使CE升高。这说明固定Student表示中仍有该头可利用的类内域信号，原头存在适应余地。原头的低域判别贡献不能直接解释为域信息已被充分去除。','',
        '该结果支持登记一个ROI头跟踪能力的探索性训练对照：保持损失与所有主训练设置，在每次主反传前对detached ROI特征额外优化一次ROI头。它不证明动态训练中头一定跟踪不足，也不证明额外优化会改善检测；需要完整100轮和标准选权验证。C02类别输入、C03目标刷新是另外两个因素，因此可以独立并行。']
    else:lines+=['','固定头适应没有同时满足两状态的预设条件，不据此启动更强判别器训练。']
    report.write_text(base+'\n\n'+'\n'.join(lines)+'\n')
    done=read(ROOT/'completion.json');done.pop('training_updates',None)
    done.update(detector_optimizer_updates=0,head_tracking_complete=True,head_tracking_updates_per_anchor=12740,
        head_tracking_epochs=20,head_tracking_source_only=True)
    write(ROOT/'completion.json',done)
    print('HEAD_TRACKING_REPORT_COMPLETE',flush=True)


if __name__=='__main__':main()
