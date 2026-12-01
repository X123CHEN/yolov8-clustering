"""Inventory preserved experiments and fix source image splits before probes."""
import platform
import shutil

import numpy as np
from sklearn.model_selection import train_test_split

from common import ROOT, PROJECT, CLASSES, experiments, metadata, read, write, csv_write


def main():
    folders = experiments()
    rows = []
    for tag, folder in sorted(folders.items()):
        config = read(folder / 'run_config.json')
        done = read(folder / 'completion.json')
        best = read(folder / 'best_checkpoint.json')
        caches = sorted((folder / 'domain_cache').glob('epoch_*.npz'))
        rows.append(dict(experiment=tag, folder=str(folder),
            snapshot=str(folder.parent / 'source_snapshot'),
            config=str(folder / 'run_config.json'),
            best_weights=str(folder / 'best_epoch_weights.pth'), best_epoch=best['epoch'],
            train_epochs=done['epochs_completed'],
            evaluated=read(folder / 'testing/completion.json')['domains_completed'],
            caches=';'.join(p.name for p in caches),
            historical_model_snapshots=False,
            target_mode=config.get('mode'),
            feature_model=config.get('online_feature_model')))
    assert set(folders) == {f'T{i:02d}' for i in range(1, 38)} | {f'M{i:02d}' for i in range(1, 8)}
    assert all(r['train_epochs'] == 100 and r['evaluated'] == 7 for r in rows)
    csv_write(ROOT / 'inventory.csv', rows)
    paths = read(folders['T02'] / 'domain_cache/image_index.json')
    meta = metadata()
    assert len(paths) == 12742 and set(paths) == set(meta)
    countries = np.array([meta[p]['country'] for p in paths])
    ids = np.arange(len(paths))
    fitval, test = train_test_split(ids, test_size=.2, random_state=11, stratify=countries)
    train, val = train_test_split(fitval, test_size=.25, random_state=11, stratify=countries[fitval])
    split = [''] * len(paths)
    for name, selected in [('train', train), ('validation', val), ('test', test)]:
        for i in selected:
            split[int(i)] = name
    write(ROOT / 'image_index.json', paths)
    write(ROOT / 'image_split.json', dict(seed=11, stratification='country only',
        train=sorted(train.tolist()), validation=sorted(val.tolist()), test=sorted(test.tolist()),
        image_index=str(ROOT / 'image_index.json'),
        scope='source training images only; all ROIs of an image stay together'))
    csv_write(ROOT / 'image_split.csv', [dict(image=p, country=countries[i], split=split[i]) for i, p in enumerate(paths)])
    config = dict(seed=11, allowed_gpus=[4, 5], semantic_experiments=['T02','M04','T19','T25'],
        roi_experiments=['T02','M04','T05','T25'],
        feature_layers=['feat2_40x40', 'feat3_20x20'],
        pooling='GT box integer-grid mean pooling, identical to preserved pooled_objects',
        preprocessing='RGB BICUBIC direct resize640, float32 /255, no augmentation',
        checkpoint='minimum source validation detection loss; detection EMA',
        probe=dict(model='multinomial logistic regression', C=1.0, max_iter=1000,
            class_weight='balanced', scaler='StandardScaler fit on train images/ROIs only',
            regularization_search=False, model_selection=False),
        permutation_repeats=199, bootstrap_repeats=200,
        source_only=True, fab='audit only; no implementation modification',
        training='one mechanism only, conditional on completed evidence; no grids')
    write(ROOT / 'study_config.json', config)
    shutil.copy2(PROJECT / '潜在域语义审计与类别条件域对抗研究执行方案.md', ROOT / '研究执行方案.md')
    write(ROOT / 'environment_cpu.json', dict(python=platform.python_version(), numpy=np.__version__))
    (ROOT / 'experiment_inventory.md').write_text(
        '# 实验与产物清单\n\nT01—T37、M01—M07共44组，均有100轮训练和七域完成产物。'
        '逐组源码、配置、选权及缓存路径见[inventory.csv](inventory.csv)。\n\n'
        '源训练12742张；统一图像级60%/20%/20%探针划分见image_split.json。'
        '国家分层只用于划分与事后分析，不参与聚类拟合。原1592张检测源验证集不进入此探针划分。\n\n'
        '仅有best/last检测EMA与第100轮training_state；历史刷新前后完整模型快照缺失。'
        '样本级域标签/距离/软目标仍可用于标签关系审计，不能恢复历史batch-hard实际triplet。\n\n'
        'T02/M04为主要语义对象；T19/T25为辅助。ROI比较追加同对抗权重Hard Fixed T05作为辅助对照。'
        'T02与M04并非单变量配对，不将两者特征差异直接归因于Online。\n')
    (ROOT / '实验计划.md').write_text(
        '# 潜在域语义与类别条件研究\n\n'
        '仅使用GPU4、5，启动前检查进程、用户、显存及利用率。新产物全部位于本目录，旧实验不覆盖。\n\n'
        '顺序：44组盘点→源训练语义审计与代表图像→冻结检测EMA的GT ROI特征/线性探针→'
        'FAB初始域与在线目标关系审计→证据决策→至多一个最小机制训练。\n\n'
        '固定分析配置见study_config.json；探针C=1不搜索，图像级统一划分，标准化仅在train拟合。'
        '统计置换199次，图像分组bootstrap200次；报告不平衡、样本量和关联而非因果。\n\n'
        '语义条件关联：多标签出现向量、四类实例数；控制国家分析类别/簇，控制出现向量及实例数分箱分析国家/簇。'
        '代表图像每簇近/模糊/远各20张，主对象保留初始、所选权重实际使用、最后刷新版本。\n\n'
        '候选入选需要源训练证据：类别与簇控制国家后仍有关联，并且同类别ROI的域差异有类别依赖。'
        '这些证据只能支持开展条件对齐检验，不证明现有对抗已损伤类别信息。'
        '无明确单项支持则停止模型训练，报告缺失证据。\n\n'
        '若训练：M04直接对照，100轮seed11/batch12/640，最低源验证检测loss选EMA，标准七域评估；'
        '保留FAB、初始化、原损失，新增单机制及单一预设权重，保存刷新前后状态；未见域不参与决策。\n')
    print('Inventoried', len(rows), 'experiments; source image splits', len(train), len(val), len(test))


if __name__ == '__main__':
    main()
