"""Freeze the single class-input ablation; keep all C01 training parameters."""
import difflib
from pathlib import Path
import shutil

from common import ROOT, MECHANISM, read, write

NAME = 'C02_online_unconditional_roi'
DEST = MECHANISM / 'round07_roi_condition_control_100ep_seed11_20261107'


def main():
    assert read(ROOT/'model_validation/final_verification.json')['passed']
    assert not DEST.exists(), 'Inspect an existing batch instead of overwriting it.'
    DEST.mkdir()
    old = ROOT/'model_validation/source_snapshot'
    new = DEST/'source_snapshot'
    shutil.copytree(old, new, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    cfg = read(ROOT/'model_validation/configs/C01_online_class_conditional.json')
    cfg.update(experiment=NAME, title='C01匹配对照：类别条件置零，保留ROI域约束',
        reference_experiment='C01_online_class_conditional',
        change_summary='仅将共享ROI头的4维真实类别one-hot改为4维常零；结构、初始化、损失权重与日程保持',
        hypothesis='区分类别条件输入和新增实例级域约束的作用；源诊断已确认条件输入影响输出，但不能归因训练效果')
    write(DEST/'configs'/f'{NAME}.json', cfg)
    with (new/'component_config.py').open('a') as f:
        f.write('\nEXPERIMENTS.update('+repr({NAME:cfg})+')\n')
    rel='new_experiments/component_ablation/class_conditional.py'
    path=new/rel
    text=path.read_text()
    original='condition=F.one_hot(classes.long(),num_classes=4).to(features.dtype).detach()'
    assert text.count(original)==1
    path.write_text(text.replace(original,'condition=features.new_zeros((len(features),4))'))
    rel='new_experiments/component_ablation/training.py'
    path=new/rel
    text=path.read_text()
    assert text.count("conditional_head='concat GT onehot; 516-128-2 LeakyReLU shared MLP'")==1
    path.write_text(text.replace("conditional_head='concat GT onehot; 516-128-2 LeakyReLU shared MLP'",
                                "conditional_head='concat four constant zeros; 516-128-2 LeakyReLU shared MLP'"))
    patch=[]
    for rel in ['component_config.py','new_experiments/component_ablation/class_conditional.py',
                'new_experiments/component_ablation/training.py']:
        patch.extend(difflib.unified_diff((old/rel).read_text().splitlines(True),
            (new/rel).read_text().splitlines(True),fromfile='C01/'+rel,tofile='C02/'+rel))
    (DEST/'source_changes.patch').write_text(''.join(patch))
    for name in ['common.py','image_index.json','image_split.json','analyze_features.py','extract_roi.py']:
        shutil.copy2(ROOT/name,DEST/name)
    common=(DEST/'common.py').read_text()
    common=common.replace('    return result\n',
        "    result['C01']=Path("+repr(str(ROOT/'model_validation/C01_online_class_conditional'))+")\n"
        "    result['C02']=ROOT/"+repr(NAME)+"\n    return result\n")
    (DEST/'common.py').write_text(common)
    for name, previous, replacement in [
        ('extract_roi.py',"folder=(ROOT/'model_validation/C01_online_class_conditional') if args.experiment=='C01' else experiments()[args.experiment]","folder=experiments()[args.experiment]"),
        ('analyze_features.py',"folder=(ROOT/'model_validation/C01_online_class_conditional') if tag=='C01' else experiments()[tag]","folder=experiments()[tag]")]:
        path=DEST/name;text=path.read_text();assert text.count(previous)==1
        text=text.replace(previous,replacement)
        if name=='extract_roi.py':
            text=text.replace("read(ROOT/'autonomous_execution_policy.json')",
                              'read(Path('+repr(str(ROOT/'autonomous_execution_policy.json'))+'))')
        path.write_text(text)
    for directory in ['logs','launches','checks']:(DEST/directory).mkdir()
    write(DEST/'study_reference.json',dict(C01_study=str(ROOT),C01_run=str(ROOT/'model_validation/C01_online_class_conditional'),
        C01_source=str(old),shared_policy=str(ROOT/'autonomous_execution_policy.json'),name=NAME,
        python='/data4/czh/anaconda3/envs/yolo_dg/bin/python',
        stats_python=str(ROOT.parents[2]/'stage0-latent_domain_analysis/.venv/bin/python')))
    (DEST/'实验计划.md').write_text('''# C02类别输入匹配对照

## 源证据与问题

C01所选配对Student/ROI头的固定96张源图像诊断表明：类别输入置零使预测域翻转30.05%，梯度余弦批中位数0.9517。类别输入确实起作用，但这既不证明保护类别，也不区分新增ROI约束与类别条件的训练贡献。源训练特征的固定类别探针也没有提供类别信息得到保护的证据。

因此开展一个从头训练的匹配对照。方向和权重不依据七域或未见域AP选择；不搜索权重、温度、结构或刷新日程。C01为直接对照，M04用于判断新增ROI约束的贡献，T02为性能参照。

## 唯一改动与协议

C02仅将ROI判别器的4维真实类别one-hot替换为4维常零。共享头仍为516→128→2、66434参数，保留同一初始化与随机序列。四个常零输入列不接收训练信号，这是去掉类别条件的预期结果，报告名义结构相同而有效输入不同。

新增损失权重固定沿用C01的0.22017749279966878，不重新标定，避免同时改变强度；原图像域权重0.029158658325890714、FAB0.3、实际T0、Student25/10、目标率1均保持。类标签仍用于原检测/FAB和审计计数。

100轮seed11/batch12/640，按最低源验证检测loss选择检测EMA，标准单视图七域9433张；同协议源ROI特征与固定探针。保留全部刷新前后状态、完整Student/EMA/头/优化器/RNG/目标及额外batch记录。旧C01/T/M产物不覆盖。

## 检查与否定条件

启动前检查真实类别变化不影响C02输出、GRL符号、目标detach、损失归一化和空ROI；零新增权重三步应精确复现已保存C01零权重检查。非零三步必须产生有限的ROI梯度，初始Student/软目标与C01一致，常零输入列保持初始化值。失败修复实现，不进入正式训练。

C01与C02差异只能支持当前单seed条件输入的作用，不能直接证明类别保护的因果机制或跨seed收益。若匹配对照不支持条件输入收益，则不继续宣称本条件实现改善检测；若两种ROI约束都未优于M04，先检查源目标适用性和梯度，不能据此扩大参数网格。源/未见/七域及逐类指标完整报告，不按七域结果重选权重或checkpoint。FAB只审计不修改。

## 执行与留痕

worker.py在每次GPU作业前重新检查授权0/1/4/5的进程、用户、显存及利用率，只用空闲卡。实现检查、正式训练、七域、特征、源探针与核验顺序接续，50及100轮节点各一次事件通知。源码与差异、固定配置、环境、命令、PID/检查及日志均在本批独立目录。
''')
    write(DEST/'status.json',dict(phase='prepared',complete=False,implementation_verified=False))
    print(DEST)


if __name__=='__main__':main()
