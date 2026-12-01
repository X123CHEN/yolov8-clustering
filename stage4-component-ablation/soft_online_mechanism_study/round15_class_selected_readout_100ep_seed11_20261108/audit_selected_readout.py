"""Source cached-ROI replay of the selected C06 GT-class domain readouts."""
from pathlib import Path
import sys
import numpy as np
import torch
from common import ROOT,read,write,csv_write


def main():
    torch.set_num_threads(2);torch.manual_seed(11)
    cfg=read(ROOT/'study_reference.json');data=ROOT/'selected_head_audit/selected_best';out=ROOT/'selected_readout_audit';out.mkdir(exist_ok=True)
    assert not (out/'completion.json').exists(),'Preserve a completed audit.'
    assert read(data/'completion.json')['checkpoint_epoch']==read(ROOT/cfg['name']/'best_checkpoint.json')['epoch']==26
    features=np.load(data/'roi_feat3.npy',mmap_mode='r');index=read(data/'roi_index.json')
    owners=np.asarray([r['image_index'] for r in index]);classes=np.asarray([r['category'] for r in index]);counts=np.bincount(owners,minlength=12742)
    q=np.load(data/'actual_soft_targets.npy').astype(np.float64)
    test=np.asarray(read(ROOT/'image_split.json')['test']);mask=np.isin(owners,test)
    assert len(index)==27475 and len(test)==2549
    sys.path.insert(0,str(ROOT/'source_snapshot'))
    from new_experiments.component_ablation.class_conditional import ConditionalROIDiscriminator
    head=ConditionalROIDiscriminator().eval();head.load_state_dict(torch.load(data/'roi_head.pt',map_location='cpu'),strict=True)
    predictions=[]
    with torch.inference_mode():
        for start in range(0,len(owners),4096):
            f=torch.from_numpy(np.array(features[start:start+4096],copy=True));c=torch.from_numpy(classes[start:start+4096])
            hidden=head.net(torch.cat([f,torch.zeros(len(f),4)],1));logits=torch.stack([r(hidden) for r in head.readouts],1)
            if start==0:assert torch.equal(head(f,c,0.),logits[torch.arange(len(f)),c])
            predictions.append(logits.softmax(2).numpy())
    predictions=np.concatenate(predictions).astype(np.float64)
    all_ce=-(q[owners,None,:]*np.log(predictions.clip(1e-30))).sum(2)
    selected_ce=all_ce[np.arange(len(index)),classes]
    wrong_ce=(all_ce.sum(1)-selected_ce)/3
    def image_values(values):return np.bincount(owners,weights=values/counts[owners],minlength=12742)[test]
    values={'gt_selected':image_values(selected_ce),'wrong_readouts_mean':image_values(wrong_ce)}
    for shift in [1,2,3]:values[f'cyclic_class_shift{shift}']=image_values(all_ce[np.arange(len(index)),(classes+shift)%4])
    rng=np.random.default_rng(11);bootstrap=rng.integers(0,len(test),size=(200,len(test)))
    rows=[]
    for name,v in values.items():
        delta=v-values['gt_selected'];lo,hi=np.quantile(delta[bootstrap].mean(1),[.025,.975])
        rows.append(dict(condition=name,ce=float(v.mean()),ce_minus_gt_selected=float(delta.mean()),paired_delta_ci_low=float(lo),paired_delta_ci_high=float(hi),test_images=len(test),bootstrap_repeats=200))
    expected=read(data/'head_tracking/completion.json')['original_test_ce'];assert np.isclose(rows[0]['ce'],expected,atol=1e-8)
    category=[]
    for c in range(4):
        selected=mask&(classes==c);w=1/counts[owners[selected]]
        row=dict(gt_class=['D00','D10','D20','D40'][c],test_rois=int(selected.sum()),image_weighted_roi_mass=float(w.sum()),correct_readout_ce=float(np.average(selected_ce[selected],weights=w)),wrong_readouts_mean_ce=float(np.average(wrong_ce[selected],weights=w)))
        row.update({f'readout{i}_ce':float(np.average(all_ce[selected,i],weights=w)) for i in range(4)});category.append(row)
    csv_write(out/'condition_comparison.csv',rows);csv_write(out/'per_class_readout.csv',category)
    np.savez(out/'per_image_ce.npz',image_indices=test,**values)
    lines=['# C06所选类别输出层源重放','',
        '复用所选26轮配对Student ROI缓存与原域头；q为实际25轮目标。固定2549张probe-test源图像，以每图所有ROI平均CE再平均图像。固定特征，比较真实类别输出与三种循环错配；wrong mean为三个错误输出各自CE的平均，不是预测融合。无优化器更新或GPU提取。','',
        '|输出选择|CE|相对真实类别CE差|配对图像95%区间|','|---|---|---|---|']
    for r in rows:lines.append(f"|{r['condition']}|{r['ce']:.6f}|{r['ce_minus_gt_selected']:+.6f}|[{r['paired_delta_ci_low']:+.6f},{r['paired_delta_ci_high']:+.6f}]|")
    lines+=['','逐类交叉输出CE保存于per_class_readout.csv，按每图ROI权重计算类条件均值。200次图像bootstrap为描述性区间，未作多重比较校正。检测/原头训练已见源图像，不能视为未见泛化。','',
        '该重放只回答已训练头的类别选择是否影响源域预测，不证明Student类别信息得到保护，也不把域CE变化替代检测收益。头参数增加774及实际目标差异已在完整对照中报告。C06检测改进假设未获当前结果支持，不扩大输出层/宽度/权重网格；既有C07按其独立源依据继续。']
    (out/'诊断结果.md').write_text('\n'.join(lines)+'\n')
    write(out/'completion.json',dict(complete=True,source_only=True,checkpoint_epoch=26,source_rois=27475,test_images=2549,student_updates=0,head_updates=0,new_gpu_jobs=0,unseen_ap_used=False,correct_class_selection_verified=True,wrong_minus_correct_ce=rows[1]['ce_minus_gt_selected'],paired_delta_ci=[rows[1]['paired_delta_ci_low'],rows[1]['paired_delta_ci_high']],report=str(out/'诊断结果.md')))
    print('C06_CACHED_READOUT_AUDIT_COMPLETE',rows,flush=True)


if __name__=='__main__':main()
