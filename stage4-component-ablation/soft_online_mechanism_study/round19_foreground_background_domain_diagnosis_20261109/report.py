"""Report source foreground/background descriptor evidence and its training scope."""
import csv
from common import ROOT,read,write


def rows(p):return list(csv.DictReader(p.open()))


def main():
    for tag in ['T02','M04']:assert read(ROOT/tag/'analysis_complete.json')['complete']
    assert read(ROOT/'fixed_S0_complete.json')['complete']
    lines=['# 前景/背景域描述来源诊断结果','',
        '冻结T02/M04各自源验证所选检测EMA，在同一前向比较feat1全图、GT框并集前景与框外背景统计。两模型各12742张源图像均满足区域有效条件，前景/背景均未剔除图像；固定图像划分7644/2549/2549，probe-test不是检测未见域。', '',
        '|模型|区域|国家NMI|类别组合NMI|国家CMI/控制类别|类别CMI/控制国家|','|---|---|---|---|---|---|']
    for tag in ['T02','M04']:
        for r in rows(ROOT/tag/'associations.csv'):lines.append('|'+tag+'|'+r['region']+'|'+ '|'.join(f"{float(r[k]):.6f}" for k in ['country_nmi','category_pattern_nmi','country_cmi_given_categories','category_cmi_given_country'])+'|')
    lines+=['','背景较全图的类别条件关联降低，同时国家条件关联也有下降；不是所有指标都占优。控制国家后类别CMI的配对下降区间，两模型均不跨0；关联为固定聚类的源描述统计，bootstrap不包含重拟合不确定性，置换p未作多重比较校正。','',
        '|模型|背景相对全图的国家BA差/pp|D00差/pp|D10差/pp|D20差/pp|D40差/pp|','|---|---|---|---|---|---|']
    for tag in ['T02','M04']:
        effect={r['probe']:float(r['delta_ba']) for r in rows(ROOT/tag/'paired_probe_effects.csv') if r['region']=='background'}
        lines.append('|'+tag+'|'+ '|'.join(f'{100*effect[k]:+.4f}' for k in ['country','presence_D00','presence_D10','presence_D20','presence_D40'])+'|')
    lines+=['','背景保留了几乎全部国家线性可解码性，D10/D20/D40出现探针下降约2—3pp，配对区间均低于0，D00区间跨0。前景四类出现探针明显更高；GT框区域有更多类别线索。国家探针接近饱和，不能据此证明潜在域质量或跨域检测收益。','',
        '## 保持训练S0的敏感性复核','',
        '|模型|区域|国家NMI|类别CMI/控制国家|T0下目标熵|簇规模|','|---|---|---|---|---|---|']
    for r in rows(ROOT/'fixed_S0_comparison.csv'):lines.append(f"|{r['experiment']}|{r['region']}|{float(r['country_nmi']):.6f}|{float(r['category_cmi_given_country']):.6f}|{float(r['entropy_at_T0']):.6f}|{r['cluster0']}/{r['cluster1']}|")
    lines+=['','原S0/T0下同样观察到背景类别条件关联下降，簇未塌缩；不需要同时重拟合标准化或搜索温度。这里仍是冻结所选EMA的离线敏感性，不是25轮真实训练结果。','',
        '## 代表图像与限制','',
        '每个模型/区域/簇的近中心、相对距离间隙小和远中心各20张均有索引及缩略图，见T02/representatives、M04/representatives与representative_index.json。已检查M04背景近中心图：一个簇的示例主要为日本窄街道/街景视角，另一个主要为印度/美国更开阔的车载道路视角。这只支持可见采集条件关联。','',
        'GT框外仍有路面纹理、标线、车辆、天空及可能未标病害；框内也并非纯病害像素。背景只是框外区域，不能称纯风格。country是代理；检测器已见源图像，探针划分不等于独立泛化验证。背景与全图簇ARI约0.91，属于较小的域描述干预，不证明新域更正确。','',
        '## 下一项单机制','',
        '源证据支持登记C08背景Online域描述，以M04为直接对照：只在25/35/...刷新时改用GT框外同维均值/标准差，原历史全图初始化软硬目标、S0、T0、K-means及FAB原初始硬域分组不变；不增加ROI对抗，不结合C07新日程。GT框几何参与源域描述，国家/类别ID不参与聚类拟合，测试不需要GT。','',
        '这是待验证假设，须通过M04主流程精确回归、完整源刷新检查及100轮标准协议检验检测收益。若未改善，不扩大背景比例、距离、温度或权重网格；只因类别混杂降低不能宣称成功。所有旧实验保留。']
    (ROOT/'诊断结果.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completion.json',dict(complete=True,source_only=True,experiments=['T02','M04'],source_images_per_model=12742,common_valid_images_per_model=12742,student_updates=0,new_detector_training=False,background_reduces_some_category_information=True,domain_related_information_retained_in_source_probes=True,background_is_pure_style=False,unseen_ap_read=False,decision='C08: Online-refresh-only GT-box-complement descriptors; original initialization/S0/T0/FAB groups preserved',report=str(ROOT/'诊断结果.md')))
    print('FOREGROUND_BACKGROUND_DIAGNOSIS_REPORTED',flush=True)


if __name__=='__main__':main()
