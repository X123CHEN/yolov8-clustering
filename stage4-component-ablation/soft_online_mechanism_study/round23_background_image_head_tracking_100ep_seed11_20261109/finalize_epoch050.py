"""Record the fixed C09 fifty-epoch source audit and unchanged continuation."""
import csv,json
from datetime import datetime
from common import ROOT,read,write


def main():
    out=ROOT/'C09';assert read(out/'protocol_verification.json')['passed']
    rows=list(csv.DictReader((out/'source_validation_comparison.csv').open()))
    best={tag:min([r for r in rows if r['experiment']==tag],key=lambda r:float(r['source_val_loss'])) for tag in ['C08','C09']}
    text=(f"\nC08/C09前50轮源验证最低loss分别{float(best['C08']['source_val_loss']):.9f}/{float(best['C09']['source_val_loss']):.9f}，均在{best['C09']['epoch']}轮；当前不据此判断最终检测收益。"
          '\n\nC09在35/45轮刷新JS约0.004207/0.006841，C08约0.002930/0.002923；25轮目标完全相同，后续目标改变与训练反馈相容。26—35、36—45、46—50轮加权域/检测梯度范数比中位数约0.002394/0.001752/0.001187，C08约0.002683/0.002277/0.001891；C09余弦中位数均为接近零的小负值，没有支持整体方向改善。头更新次数增加不等于域反馈更强或检测更好，35轮以后不解释更早的28轮权重。\n\n继续原100轮、最低源验证检测loss选检测EMA；训练结束自动标准单视图七域和源探针，完成事件再分析。不修改权重、日程或FAB，不新增候选训练。\n')
    report=out/'节点结论.md';old=report.read_text();marker='\nC08/C09前50轮源验证最低loss';old=old.split(marker,1)[0];report.write_text(old+text)
    write(out/'source_interpretation.json',dict(prefix_epochs=50,minimum_source_val={tag:dict(epoch=int(r['epoch']),loss=float(r['source_val_loss'])) for tag,r in best.items()},observations='Extra head updates change gradients and subsequent targets; no consistent directional advantage in existing probes',hypothesis='Whether improved head adaptation yields detection benefit remains for complete training and evaluation',decision='continue original100 without changes',unseen_AP_read=False))
    mechanism=ROOT.parent;study=mechanism/'semantic_conditional_study_20261106'
    paragraph='C09第50轮源核验通过：前25轮完整状态与C08逐项相同，26—50轮额外图像头更新26550次；固定45轮快照证实BN统计每批一次、Student/EMA每批一次。固定S0/T0、权重与25/35/45刷新/原FAB分组保持。既有梯度和源轨迹没有给出检测收益结论，继续原100轮与自动标准评估。[50轮源报告](round23_background_image_head_tracking_100ep_seed11_20261109/C09/节点结论.md)。'
    p=mechanism/'实验总览.md';s=p.read_text();header='## 当前状态\n\n';assert header in s;s=s.replace(header,header+paragraph+'\n\n',1);p.write_text(s)
    p=study/'autonomous_execution_policy.json';policy=read(p);policy.setdefault('epoch050_source_audit_results',{})['C09']=dict(complete=True,report=str(report),protocol_verification=str(out/'protocol_verification.json'),decision='continue unchanged to100');write(p,policy)
    event=dict(event='C09_epoch050_source_audit_completed',time=datetime.now().isoformat(),batch=str(ROOT),source_only=True,report=str(report),extra_head_updates=26550,BN_statistics_once_per_joint_step=True,training_changed=False,new_GPU_jobs=0,decision='continue unchanged to100')
    with (study/'continuation_events.jsonl').open('a') as f:f.write(json.dumps(event,ensure_ascii=False)+'\n')
    write(out/'audit_execution.json',dict(commands=[['/data4/czh/anaconda3/envs/yolo_dg/bin/python',str(ROOT/'audit_epoch050.py')],['/data4/czh/anaconda3/envs/yolo_dg/bin/python',str(ROOT/'finalize_epoch050.py')]],cpu_only=True,current_best_and_test_AP_read=False,completed=datetime.now().isoformat()))
    print('C09_EPOCH050_RECORDED',best,flush=True)


if __name__=='__main__':main()
