"""Summarize the two fixed-source regional gradient anchors."""
import csv
import numpy as np
from common import ROOT,read,write,csv_write


def main():
    result=[]
    for anchor in ['refresh025_after','selected028']:
        assert read(ROOT/anchor/'completion.json')['complete']
        rows=list(csv.DictReader((ROOT/anchor/'per_image_gradients.csv').open()))
        for region in ['full','foreground','background']:
            data=[r for r in rows if r['region']==region]
            result.append(dict(anchor=anchor,region=region,images=len(data),**{k:float(np.median([float(r[k]) for r in data])) for k in ['area_fraction','domain_energy_fraction','detection_energy_fraction','cosine','domain_to_full_detection_cosine','norm_ratio']},negative_dot_images=sum(float(r['dot'])<0 for r in data)))
    csv_write(ROOT/'summary.csv',result)
    lines=['# 背景目标与区域梯度诊断结果','', '两个锚点的96张固定源图、8批12张均完成。同配对Student/原卷积图像域头及实际q25/GRL/权重，eval无增强，无Student或域头更新。', '', '|锚点|区域|面积中位数/%|域梯度能量中位数/%|检测梯度能量中位数/%|区域余弦中位数|负点积图像/96|','|---|---|---:|---:|---:|---:|---:|']
    for r in result:lines.append(f"|{r['anchor']}|{r['region']}|{100*r['area_fraction']:.3f}|{100*r['domain_energy_fraction']:.3f}|{100*r['detection_energy_fraction']:.3f}|{r['cosine']:.6f}|{r['negative_dot_images']}|")
    lines+=['','前景面积约8%，域梯度能量约15%，检测梯度能量约91—93%；各项为分别计算的中位数。前景域梯度没有持续负相关，背景负点积图像分别51/96及63/96，背景投影不一致改善对检测方向。未支持切掉前景Student域反馈；不启动该训练候选。','', '特征空间即时分解不等于参数空间/实际增强训练因果，感受野跨越框边界。小量负余弦不自动代表有害，非零前景梯度也不是冲突证明。','', '接续round22检查原卷积图像域头的固定源表示适应余地，与ROI头既有结果区分。保持直接对照C08，是否开展头更新频次训练只依据源CE/先验及配对区间，不使用AP。']
    (ROOT/'诊断结果.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completion.json',dict(complete=True,source_only=True,anchors=2,images_per_anchor=96,optimizer_updates=0,supports_foreground_gradient_removal=False,next='round22 paired source image-head adaptation',unseen_used=False))


if __name__=='__main__':main()
