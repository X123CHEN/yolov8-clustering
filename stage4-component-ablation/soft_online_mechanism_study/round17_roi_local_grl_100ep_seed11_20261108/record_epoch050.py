"""Record the completed C07 source-prefix audit and continuation decision."""
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np

ROOT=Path(__file__).resolve().parent
M=ROOT.parent
S=M/'semantic_conditional_study_20261106'


def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


def main():
    a=read(ROOT/'C07/analysis.json');assert a['verification_passed']
    before=read(M/'round13_roi_adversarial_warmup_100ep_seed11_20261108/C05/analysis.json')
    c7=ROOT/'C07_online_roi_local_grl_warm25';c5=M/'round13_roi_adversarial_warmup_100ep_seed11_20261108/C05_online_roi_grl_warm25'
    with np.load(c7/'domain_cache/epoch_025.npz') as x,np.load(c5/'domain_cache/epoch_025.npz') as y:
        matched={k:bool(np.array_equal(x[k],y[k])) for k in ['centers','hard','soft','distances']}
    audits=[json.loads(line) for line in (c7/'epoch_audit.jsonl').read_text().splitlines()][:50]
    onset=next(g for r in audits for g in r['gradient_checks'] if g['step']==25*1062)
    last=audits[-1]['gradient_checks'][-1]
    gradients=[r for r in a['gradients'] if r['loss']=='conditional']
    ref={r['window']:r for r in before['gradients'] if r['loss']=='conditional'}
    lines=['# C07第50轮节点结论','',
        '固定前50轮源核验通过，保持原100轮训练。仅CPU读取源轨迹、25/35/45缓存与25轮不可变快照；未读取当前best或测试AP，未启动GPU任务。','',
        '- 第1—25轮ROI输入detach、ROI特征梯度为0；ROI头持续训练，25轮ROI头和图像头Adam计数均26550。Student检测、FAB与图像域对抗持续正常训练。',
        f"- 第26轮首步ROI GRL={onset['conditional_grl_coeff']:.6f}，图像GRL={onset['grl_coeff']:.6f}。之后ROI按启用后步数与剩余75轮计算，图像分支仍按完整100轮全局进度。已有探针逐项符合两套原gamma10公式。",
        f"- 第50轮最后一个已有探针中，ROI GRL={last['conditional_grl_coeff']:.6f}，图像GRL={last['grl_coeff']:.6f}。权重仍为ROI0.22017749279966878、图像0.029158658325890714、FAB0.3；每批头更新一次。",
        '- 固定实际T0=111.03002952565828、Student25/10、目标率1及原初始化目标保持；25/35/45轮距离重现、中心全量重拟合、软目标公式和刷新首batch路由核验通过。',
        '- 与C05首次25轮缓存的逐项比较：'+str(matched)+'。此处不替代完整Student/头状态的配对核验。','',
        '|窗口|C05 ROI/检测梯度范数中位数|C07 ROI/检测梯度范数中位数|C07余弦中位数|','|---|---|---|---|']
    for r in gradients:
        if r['window']=='prefix_selected_trajectory':continue
        lines.append(f"|{r['window']}|{ref[r['window']]['weighted_domain_detection_norm_median']:.8f}|{r['weighted_domain_detection_norm_median']:.8f}|"+('n/a' if r['cosine_median'] is None else f"{r['cosine_median']:+.8f}")+'|')
    lines+=['',f"前50轮源验证最低在第{a['prefix_source_validation_min_epoch']}轮，loss={a['prefix_source_validation_min_loss']:.9f}，经历刷新{a['prefix_selected_refreshes']}。仅描述固定前缀，不代替最终100轮选权。",'',
        'GRL进度和梯度变化说明设计生效，不能据此宣称同步改善、类别保护或检测收益。保持既定100轮seed11、源验证检测loss选检测EMA及标准单视图七域自动链，FAB不变；不按中途AP换方案、不扩参数网格。后续源同步复核与域描述来源诊断仍按C07完成后的条件计划接续，本节点不启动其他候选。']
    (ROOT/'C07/节点结论.md').write_text('\n'.join(lines)+'\n')
    result=dict(complete=True,experiment='C07',prefix_epochs=50,source_only=True,roi_and_image_dann_schedules_verified=True,roi_grl_at_onset=onset['conditional_grl_coeff'],image_grl_at_onset=onset['grl_coeff'],head_steps_at025=26550,first_refresh_cache_matches_C05=matched,fixed_weights_verified=True,unseen_ap_read=False,current_best_read=False,training_modified=False,new_gpu_jobs=0,decision='continue unchanged to100',report=str(ROOT/'C07/节点结论.md'),command=['/data4/czh/anaconda3/envs/yolo_dg/bin/python',str(ROOT/'audit_epoch050.py'),'--experiment','C07'],log=str(ROOT/'logs/epoch050_audit.log'))
    write(ROOT/'C07/protocol_verification.json',result)
    p=S/'autonomous_execution_policy.json';policy=read(p);policy['updated_at']=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat();policy.setdefault('epoch050_source_audit_results',{})['C07']=dict(complete=True,report=result['report'],protocol_verification=str(ROOT/'C07/protocol_verification.json'),decision=result['decision']);write(p,policy)
    with (S/'continuation_events.jsonl').open('a') as f:f.write(json.dumps(dict(time=policy['updated_at'],trigger='C07 epoch050',source_protocol_verified=True,decision=result['decision'],report=result['report'],new_gpu_jobs=0,training_modified=False),ensure_ascii=False)+'\n')
    p=M/'实验总览.md';s=p.read_text()
    s=s.replace('当前C07在GPU4运行，已完成33/100轮、正在第34轮，训练与自动接续控制器进程均已核实存活。','C07已完成第50轮节点源核验，按原计划继续完整100轮及自动评估链。')
    s+='\n## C07第50轮节点\n\nROI启用后独立DANN与原图像域全局DANN均逐探针核验通过：26轮首步ROI系数0，图像系数0.848284；前25轮ROI头持续学习，Student其余损失正常，固定权重和25/35/45刷新核验通过。前50轮源验证最低在'+str(a['prefix_source_validation_min_epoch'])+'轮，loss='+f"{a['prefix_source_validation_min_loss']:.9f}"+'，不代替最终选权。保持原100轮，不读取中途测试AP、不新增GPU任务。见[节点结论](round17_roi_local_grl_100ep_seed11_20261108/C07/节点结论.md)。\n'
    p.write_text(s)
    print('C07_EPOCH050_RECORDED_CONTINUE_TO100',a['prefix_source_validation_min_epoch'],a['prefix_source_validation_min_loss'],matched,flush=True)


if __name__=='__main__':main()
