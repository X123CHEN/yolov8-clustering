"""Report standard seven-domain J02 FAB versus SupCon results."""
import csv
import json
from pathlib import Path

suite=Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text())

def rows(path):
    with path.open() as f: return list(csv.DictReader(f))

def write_csv(path,items):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(items[0]));writer.writeheader();writer.writerows(items)

def main():
    m=read(suite/'run_manifest.json'); folder=suite/m['experiment']
    baseline={r['domain']:r for r in rows(suite/'baseline/summary.csv')}
    actual={r['domain']:r for r in rows(folder/'testing/summary.csv')}
    assert actual.keys()==baseline.keys() and len(actual)==7
    domain=[]
    for d in baseline:
        row=dict(domain=d)
        for k in ('voc_map50','coco_map50','coco_map50_95'):
            a=float(baseline[d][k]);b=float(actual[d][k])
            row.update({k+'_J02':a,k+'_S01':b,k+'_delta_pp':100*(b-a)})
        domain.append(row)
    comparison=[]
    sources=['Japan','India','United_States']
    assert len(sources)==3, list(baseline)
    for split,ds in [('all7',list(baseline)),('source3',sources),('target4',[d for d in baseline if d not in sources])]:
        row=dict(split=split)
        for k in ('voc_map50','coco_map50','coco_map50_95'):
            a=sum(float(baseline[d][k]) for d in ds)/len(ds)
            b=sum(float(actual[d][k]) for d in ds)/len(ds)
            row.update({k+'_J02':a,k+'_S01':b,k+'_delta_pp':100*(b-a)})
        comparison.append(row)
    write_csv(suite/'per_domain_comparison.csv',domain)
    write_csv(suite/'comparison.csv',comparison)
    best=read(folder/'best_checkpoint.json')
    lines=['# J02：FAB 与 SupCon 对照','',
      'S01仅替换内容对齐损失：FAB→SupCon，权重0.3、温度0.07。100轮、seed11，最低源验证检测loss选择检测EMA；七域9433张标准单视图测试。',
      f"S01选权第{best['epoch']}轮，选权时已使用在线目标{max(0,best['epoch']-25)}轮；J02选权第30轮。",'',
      '|域/汇总|J02 FAB AP50/%|S01 SupCon AP50/%|差值/百分点|','|---|---:|---:|---:|']
    for r in domain+comparison:
        lines.append(f"|{r.get('domain',r.get('split'))}|{100*r['voc_map50_J02']:.4f}|{100*r['voc_map50_S01']:.4f}|{r['voc_map50_delta_pp']:+.4f}|")
    lines+=['','两组采用同一seed与权重选择规则，实际选权轮数可能不同。本次比较衡量替换对齐损失后的整体效果，不代表跨种子稳定优势。','']
    (suite/'测试结果.md').write_text('\n'.join(lines))
    all7=comparison[0]
    (suite.parent/'实验总览.md').write_text(f'''# SupCon 内容对齐实验

J02 为对照，仅将 FAB 替换为 SupCon；其余训练与标准单视图七域评估保持一致。

|实验|内容对齐|权重|SupCon温度|轮数|选权轮|七域VOC AP50/%|相对J02/百分点|
|---|---|---:|---:|---:|---:|---:|---:|
|J02|FAB|0.3|—|100|30|41.0190|—|
|S01|SupCon|0.3|0.07|100|{best['epoch']}|{100*all7['voc_map50_S01']:.4f}|{all7['voc_map50_delta_pp']:+.4f}|

[逐域结果]({suite.name}/测试结果.md) · [实验设置]({suite.name}/实验计划.md)
''')
    (suite/'result_summary.json').write_text(json.dumps(dict(selected_epoch=best['epoch'],comparison=comparison,domains=domain),ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__': main()
