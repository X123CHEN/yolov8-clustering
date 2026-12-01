"""Compare the two fixed source augmentation target audits."""
import csv
from common import ROOT,read,write,csv_write


def main():
    rows=[]
    for tag in ['C08','C09']:
        assert read(ROOT/tag/'completion.json')['complete']
        rows.extend(dict(experiment=tag,**r) for r in csv.DictReader((ROOT/tag/'summary.csv').open()))
    csv_write(ROOT/'summary.csv',rows)
    lines=['# 训练增强与缓存软域目标源诊断','', 'C08/C09固定第28轮Student、实际25轮中心/目标、原S0/T0，同一96张源图，原训练增强实现。三个输入分别为刷新直接缩放、同几何且恒等HSV往返、原完整增强。两个增强版本的GT框逐项一致，无参数更新或未见AP。','', '|模型|比较|有效图像|平均JS/nat|配对图像bootstrap95%区间|硬标签翻转/%|','|---|---|---:|---:|---|---:|']
    for r in rows:lines.append(f"|{r['experiment']}|{r['comparison']}|{r['images']}|{float(r['mean_js']):.6f}|[{float(r['js_ci_low']):.6f},{float(r['js_ci_high']):.6f}]|{100*float(r['hard_flip_rate']):.3f}|")
    lines+=['', '缓存→当前原图反映刷新后表示漂移与固定中心的一致性；当前原图→几何包含长宽缩放/裁切/灰条/翻转与恒等HSV往返；几何→完整增强隔离原HSV随机幅度。三组是固定控制，无阈值/温度/增强强度搜索。','', '背景样本不足2格的图像保留在source_cohort.json和NPZ中，成对统计只用相应两视图有效交集，表列出有效样本数。所有当前软目标为固定Student的诊断计算，不覆盖训练缓存。','', '增强可改变可见背景与风格，因此目标敏感性不是原缓存错误、监督有害或重算目标有检测收益的证明。eval固定表示不代替真实train BN/历史增强批次。任何下一项训练前需结合源域梯度、有效图像覆盖及几何/颜色作用，形成单项机制和明确否定条件；不据未见AP或本次翻转率直接启用Teacher/可靠性权重。']
    (ROOT/'诊断结果.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completion.json',dict(complete=True,models=['C08','C09'],images_per_model=96,source_only=True,optimizer_updates=0,unseen_used=False,targets_overwritten=False,next='source interpretation at completion event; do not infer harmful labels from sensitivity alone'))


if __name__=='__main__':main()
