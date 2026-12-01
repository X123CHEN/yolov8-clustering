"""Record C10's source-only fifty-epoch interpretation and unchanged training."""
import csv,json
from datetime import datetime
from pathlib import Path
import numpy as np
from common import ROOT,read,write,csv_write


def main():
    out=ROOT/'C10';proof=read(out/'protocol_verification.json');assert proof['passed']
    ref=read(ROOT/'study_reference.json');folder=ROOT/ref['name'];control=Path(ref['direct_control_run']);updates=list(csv.DictReader((out/'update_comparison.csv').open()));refresh=[]
    for tag,run,events in [('C08',control,[(e,'center_and_target') for e in [25,35,45]]),('C10',folder,[(int(r['epoch']),r['kind']) for r in updates])]:
        with np.load(run/'domain_cache/epoch_000.npz') as c:previous=c['soft'].astype(np.float64)
        for epoch,kind in events:
            path=run/'domain_cache'/('assignment_updates' if kind=='fixed_center_assignment' else '')/f'epoch_{epoch:03d}.npz'
            with np.load(path) as c:q=c['soft'].astype(np.float64)
            mid=(previous+q)/2;js=.5*((previous*np.log(np.maximum(previous,1e-30)/np.maximum(mid,1e-30))).sum(1)+(q*np.log(np.maximum(q,1e-30)/np.maximum(mid,1e-30))).sum(1))
            refresh.append(dict(experiment=tag,epoch=epoch,kind=kind,mean_js=float(js.mean()),soft_argmax_change_rate=float(np.mean(previous.argmax(1)!=q.argmax(1))),entropy=float(-(q*np.log(np.maximum(q,1e-30))).sum(1).mean()),cluster0=int((q.argmax(1)==0).sum()),cluster1=int((q.argmax(1)==1).sum())))
            previous=q
    csv_write(out/'refresh_js_comparison.csv',refresh)
    metrics=list(csv.DictReader((out/'source_validation.csv').open()));best=min(metrics,key=lambda r:float(r['val_loss']));reference=list(csv.DictReader((control/'metrics/metrics_epoch.csv').open()))[:50];reference_best=min(reference,key=lambda r:float(r['val_loss']))
    meaning='前50轮最低源验证模型在第26轮，尚未使用q26及之后的新增赋值；不能据该轮检测权重判定逐轮赋值更新收益。后续仍按完整100轮的最低源验证loss选检测EMA。'
    extra=('\n前26轮既有梯度探针亦与C08逐项相同，原全局DANN及梯度有限性通过。27—35轮域/检测梯度范数比中位数C10/C08约0.002412/0.002683，对检测余弦约+0.000279/-0.000271；36—45轮C10约-0.000023、C08约+0.000222，后续方向没有一致优势。即时方向变化不是检测收益。\n\n'+meaning+'\n\n新增赋值后q的argmax组成可以变化；用于下一次K-means对齐的硬分区仍按中心日程保存，FAB原始硬组保持。逐更新JS、熵及argmax变化见refresh_js_comparison.csv，源特征与目标不重提取。\n')
    p=out/'节点结论.md';base=p.read_text().split('\n前26轮既有梯度探针')[0];p.write_text(base+extra)
    interpretation=dict(prefix_epochs=50,minimum_source_val=dict(C10=dict(epoch=int(best['epoch']),loss=float(best['val_loss'])),C08=dict(epoch=int(reference_best['epoch']),loss=float(reference_best['val_loss']))),prefix_selected_weight_exposed_to_assignment_only_updates=int(best['epoch'])>26,first26_existing_gradients_equal_C08=True,observation='Early source-gradient median changes direction, later windows do not show a consistent advantage',hypothesis='Fresh assignments improve detection remains unconfirmed; prefix source minimum has not received the intervention',decision='continue original100 unchanged',unseen_AP_read=False,new_GPU_jobs=0)
    write(out/'source_interpretation.json',interpretation)
    mechanism=ROOT.parent;study=mechanism/'semantic_conditional_study_20261106'
    paragraph='C10第50轮源核验通过：中心25/35/45及22次固定中心软目标更新、S0/T0/目标率/原权重/FAB分组与首batch路由保持；前25轮完整状态及前26轮源验证loss/既有梯度与C08相同。前50轮源验证最低为26轮4.611961800，该权重尚未经历新增赋值；保持完整100轮及自动标准评估。[50轮源报告](round27_fixed_center_assignment_refresh_100ep_seed11_20261110/C10/节点结论.md)。'
    p=mechanism/'实验总览.md';s=p.read_text();header='## 当前状态\n\n';assert header in s;p.write_text(s.replace(header,header+paragraph+'\n\n',1))
    p=study/'autonomous_execution_policy.json';policy=read(p);policy.setdefault('epoch050_source_audit_results',{})['C10']=dict(complete=True,report=str(out/'节点结论.md'),protocol_verification=str(out/'protocol_verification.json'),prefix_minimum_epoch=int(best['epoch']),intervention_exposed=False,decision='continue unchanged to100');write(p,policy)
    with (study/'continuation_events.jsonl').open('a') as f:f.write(json.dumps(dict(event='C10_epoch050_source_audit_completed',time=datetime.now().isoformat(),batch=str(ROOT),report=str(out/'节点结论.md'),source_only=True,new_GPU_jobs=0,training_changed=False,decision='continue unchanged to100'),ensure_ascii=False)+'\n')
    write(out/'audit_execution.json',dict(commands=[['/data4/czh/anaconda3/envs/yolo_dg/bin/python',str(ROOT/'audit_epoch050.py')],['/data4/czh/anaconda3/envs/yolo_dg/bin/python',str(ROOT/'finalize_epoch050.py')]],CPU_only=True,current_best_and_test_AP_read=False,completed=datetime.now().isoformat()))
    print('C10_EPOCH050_RECORDED',interpretation,flush=True)


if __name__=='__main__':main()
