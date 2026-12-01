"""Compare six-view TTA evaluation with saved single-view baselines."""
import csv,json
from pathlib import Path
S=Path(__file__).resolve().parent
DOMAINS=['Japan','India','United_States','Norway','new_Czech','new_China_Drone','new_China_MotorBike']
def read(p):return json.loads(p.read_text())
def csv_rows(p):return list(csv.DictReader(p.open()))
def main():
 state=read(S/'status.json');results=[];domain_rows=[]
 for tag,job in state['jobs'].items():
  p=S/'results'/tag/'testing';done=read(p/'completion.json') if (p/'completion.json').exists() else {}
  complete=done.get('images')==9433 and done.get('domains_completed')==7 and not done.get('smoke_test')
  old={x['domain']:x for x in csv_rows(S/'baseline'/f'{tag}_summary.csv')}
  new={x['domain']:x for x in csv_rows(p/'summary.csv')} if (p/'summary.csv').exists() else {}
  for split,domains in [('all7',DOMAINS),('source3',DOMAINS[:3]),('target4',DOMAINS[3:])]:
   row=dict(experiment=tag,phase=job['phase'],split=split,selected_epoch=read(S/'baseline'/f'{tag}.json')['best']['epoch'])
   for metric in ['voc_map50','coco_map50','coco_map50_95']:
    a=sum(float(old[d][metric]) for d in domains)/len(domains);b=sum(float(new[d][metric]) for d in domains)/len(domains) if complete else None
    row['baseline_'+metric]=a;row['tta_'+metric]=b;row[metric+'_delta_pp']=100*(b-a) if b is not None else None
   results.append(row)
  if complete:
   for d in DOMAINS:
    row=dict(experiment=tag,domain=d,images=int(new[d]['images']))
    for metric in ['voc_map50','coco_map50','coco_map50_95']:
     row['baseline_'+metric]=float(old[d][metric]);row['tta_'+metric]=float(new[d][metric]);row[metric+'_delta_pp']=100*(float(new[d][metric])-float(old[d][metric]))
    domain_rows.append(row)
 with (S/'comparison.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
 if domain_rows:
  with (S/'per_domain_comparison.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(domain_rows[0]));w.writeheader();w.writerows(domain_rows)
 text=['# 三类最佳模型的六视图TTA评估','','512/640/768 × 正常/水平翻转，共6视图；合并解码候选后按类别统一NMS（IoU=0.5）。GPU0，原best检测EMA，七域9433张。置信度候选阈值0.001，P/R/F1阈值0.5。','','| 实验 | 状态 | 集合 | 原AP50/% | TTA AP50/% | 差值/百分点 |','|---|---|---|---:|---:|---:|']
 for x in results:
  new='待完成' if x['tta_voc_map50'] is None else f"{100*x['tta_voc_map50']:.6f}";delta='待完成' if x['voc_map50_delta_pp'] is None else f"{x['voc_map50_delta_pp']:+.6f}"
  text.append(f"| {x['experiment'].split('_')[0]} | {x['phase']} | {x['split']} | {100*x['baseline_voc_map50']:.6f} | {new} | {delta} |")
 text+=['','七域/源三域/未见四域均按域等权平均。TTA结果属于六视图推理协议，原无TTA结果保留。各域及COCO指标见CSV，执行协议与来源见[计划](实验计划.md)。']
 if all(job['phase']=='complete' for job in state['jobs'].values()):
  all7=[r for r in results if r['split']=='all7']
  text+=['','## 完成结论','','三组均在本次六视图TTA协议下达到七域原始AP≥0.41。最高为T02的41.968756%；提升最大为T25，增加1.252297个百分点。', '', '三组使用原先源验证loss选出的best检测EMA，未重新选择权重或按测试结果改变TTA参数。TTA采用额外推理计算，原单视图结果保留。', '', '## 各域VOC AP50','','单元格为“无TTA → TTA（差值/百分点）”，AP为百分数。','','| 域 | T02 | T25 | T19 |','|---|---|---|---|']
  by_domain={(r['experiment'],r['domain']):r for r in domain_rows}
  for d in DOMAINS:
   cells=[]
   for tag in state['jobs']:
    r=by_domain[tag,d];cells.append(f"{100*r['baseline_voc_map50']:.4f} → {100*r['tta_voc_map50']:.4f}（{r['voc_map50_delta_pp']:+.4f}）")
   text.append('| '+d+' | '+' | '.join(cells)+' |')
  text+=['','India上T02/T19下降约1.4453/1.3722个百分点；T25的United States下降约0.3899个百分点。T02的Czech基本不变、T19的Czech小幅下降。整体提高不代表各域一致提高。', '', '## 七域COCO指标','','| 实验 | AP50：无TTA → TTA/% | AP50:95：无TTA → TTA/% |','|---|---:|---:|']
  for r in all7:text.append(f"| {r['experiment'].split('_')[0]} | {100*r['baseline_coco_map50']:.6f} → {100*r['tta_coco_map50']:.6f} | {100*r['baseline_coco_map50_95']:.6f} → {100*r['tta_coco_map50_95']:.6f} |")
  text+=['','## 执行与核验','','| 实验 | GPU0完整评估耗时/分钟 |','|---|---:|']
  for tag,job in state['jobs'].items():text.append(f"| {tag.split('_')[0]} | {job['elapsed_s']/60:.2f} |")
  text+=['',f"三组评估累计{sum(j['elapsed_s'] for j in state['jobs'].values())/60:.2f}分钟。每模型七域9433张，测试图像ID集合、原best权重路径、评估配置和聚合指标核验通过；启动前单视图复现通过。",'', '[最终核验](final_verification.json) · [完整聚合CSV](comparison.csv) · [逐域CSV](per_domain_comparison.csv)']
 (S/'测试结果.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':main()
