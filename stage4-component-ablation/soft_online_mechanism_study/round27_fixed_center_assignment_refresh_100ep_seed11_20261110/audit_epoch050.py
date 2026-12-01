"""One fixed fifty-epoch source audit; no test AP or current best weights."""
import csv,json
from pathlib import Path
import numpy as np
from common import ROOT,read,write,csv_write
from verify_protocol import verify


def main():
    out=ROOT/'C10';assert not (out/'completion.json').exists()
    proof,updates,metrics,audits=verify(50);ref=read(ROOT/'study_reference.json');control=Path(ref['direct_control_run'])
    csv_write(out/'update_comparison.csv',sorted(updates,key=lambda r:r['epoch']));csv_write(out/'source_validation.csv',metrics)
    baseline=[json.loads(x) for x in (control/'epoch_audit.jsonl').read_text().splitlines()][:50];gradients=[]
    assert all(a['gradient_checks']==b['gradient_checks'] for a,b in zip(audits[:26],baseline[:26]))
    import sys
    sys.path.insert(0,str(ROOT/'source_snapshot'))
    from new_experiments.component_ablation.discriminator import dann_coefficient
    assert all(g['grl_coeff']==dann_coefficient(g['step'],100*1062) and np.isfinite(g['detection']) and g['detection']>0 and np.isfinite(g['domain']) and g['domain']>=0 for a in audits for g in a['gradient_checks'])
    assert all(np.isfinite(g['domain_det_cosine']) for a in audits for g in a['gradient_checks'] if g['domain']>0)
    proof.update(first26_existing_gradient_checks_equal_C08=True,original_global_DANN_and_finite_gradients_verified=True)
    for tag,group in [('C08',baseline),('C10',audits)]:
        for window,start,stop in [('before_extra_assignment',1,26),('after_assignment026',27,35),('after_center035',36,45),('after_center045',46,50)]:
            g=[g for a in group[start-1:stop] for g in a['gradient_checks'] if g['detection']>0 and g['domain']>0]
            gradients.append(dict(experiment=tag,window=window,probes=len(g),domain_detection_ratio_median=float(np.median([x['domain']/x['detection'] for x in g])),detection_cosine_median=float(np.median([x['domain_det_cosine'] for x in g]))))
    csv_write(out/'gradient_comparison.csv',gradients);best=min(metrics,key=lambda r:float(r['val_loss']))
    text=f"# C10第50轮源核验\n\n前25轮完整模型/EMA/域头/优化器/RNG/目标与C08相同，前26轮源验证loss逐轮相同。中心25/35/45拟合与22次固定中心赋值更新、原S0/T0/权重/目标公式/FAB分组及首batch路由核验通过；Student和图像头每批一次。\n\n前50轮源验证最低在{best['epoch']}轮，loss={float(best['val_loss']):.9f}，不代替完整训练选权。新增q第一次于第26轮完成后更新，第27轮使用；记录区分center_epoch和assignment_epoch。保持原100轮及标准自动评估，不读取当前best或测试AP。\n"
    (out/'节点结论.md').write_text(text);write(out/'protocol_verification.json',proof);write(out/'completion.json',dict(complete=True,prefix_epochs=50,source_only=True,unseen_AP_read=False,current_best_read=False,new_GPU_jobs=0,decision='continue unchanged to100'))
    print('C10_EPOCH050_PASS',flush=True)


if __name__=='__main__':main()
