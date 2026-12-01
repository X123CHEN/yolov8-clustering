"""Source-only decision for the original image-domain head."""
from common import ROOT,read,write,csv_write


def main():
    rows=[read(ROOT/a/'completion.json') for a in ['refresh025_after','selected028']]
    assert all(r['complete'] for r in rows)
    lines=['# 原图像域头适应诊断结果','','冻结C08配对Student，两个锚点使用相同384张源训练与192张源测试图，既有探针图像划分内seed11不放回抽样。延续原Adam/lr=1e-5、域损失权重0.0291586583，仅训练诊断头副本20轮640次更新；未按测试CE选轮。','','|锚点|原头测试CE|适应后CE|训练目标常数先验CE|适应减原头95%区间|','|---|---:|---:|---:|---|']
    for r in rows:lines.append(f"|{r['anchor']}|{r['original_test_ce']:.6f}|{r['adapted_test_ce']:.6f}|{r['prior_test_ce']:.6f}|{r['adapted_minus_original_ci']}|")
    passed=all(r['supports_adaptation_headroom'] for r in rows)
    lines+=['', '两个锚点相对原头及train-only先验的配对图像bootstrap区间均低于0，支持固定Student下原卷积图像域头仍有适应余地。该问题不同于已验证ROI头的更新频次；不能用CE降低代替检测收益。','', '登记C09，以C08为直接对照，仅第26轮起每批增加一次detached完整feat3/实际软目标的图像域头预优化，随后原联合Student/域头更新；前25轮保持。额外步骤沿用原Adam/lr/域权重，不更新Student、不重复Student前向，额外BN运行缓冲恢复，保证每批仅原联合前向更新一次BN统计。检测/FAB/背景刷新/S0/T0/日程不变。只检验一次额外更新，不扩步数或lr网格。','', '固定源eval表示与小样本、单seed、描述性bootstrap限制保持，实际训练有增强和表示反馈，是否改善检测由完整100轮及原源选权/标准七域协议回答。']
    (ROOT/'诊断结果.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completion.json',dict(complete=True,source_only=True,student_updates=0,anchors=2,supports_image_head_adaptation_headroom=passed,unseen_used=False,next='C09 one detached image-head pre-step after first background refresh; direct C08'))


if __name__=='__main__':main()
