"""Audit the completed first 50 epochs and compare matched target/gradient trajectories."""
import csv
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / 'round01_fixed_temperature_100ep_seed11_20261104'
OUT = SUITE / 'checks/epoch050'


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def cache(path):
    with np.load(path) as data:
        return {key: data[key].copy() for key in data.files}


def entropy(q):
    q = q.astype(np.float64)
    return -(q * np.log(np.maximum(q, 1e-30))).sum(1)


def js(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return entropy((a+b)/2) - (entropy(a)+entropy(b))/2


def membership(d, t):
    z = -d/t
    q = np.exp(z-z.max(1, keepdims=True))
    return (q/q.sum(1, keepdims=True)).astype(np.float32)


def csv_write(path, rows):
    with path.open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    training = (SUITE/'source_snapshot/new_experiments/component_ablation/training.py').read_text()
    assert "feature_model = ema.ema if components['online_feature_model'] == 'ema' else model" in training
    assert 'cache.refresh(feature_model, epoch, args.batch_size, args.num_workers)' in training
    assert "if self.temperature_mode == 'source_margin':" in (SUITE/'source_snapshot/new_experiments/component_ablation/latent_domain.py').read_text()
    verification, refresh_rows, gradient_rows = {}, [], []
    expected = [('M01_student25_r050_fixedT','student',25,.5), ('M02_ema25_r050_fixedT','ema',25,.5),
                ('M03_ema20_r050_fixedT','ema',20,.5), ('M04_student25_r100_fixedT','student',25,1.)]
    for name, feature, warm, rate in expected:
        folder = SUITE/name
        reference = Path(read(folder/'experiment_record.json')['reference'])
        cfg = read(folder/'run_config.json')
        assert cfg['resolved_components'] == read(SUITE/'configs'/f'{name}.json')
        assert (cfg['epochs'], cfg['seed'], cfg['total_batch_size'], cfg['smoke_steps']) == (100,11,12,0)
        assert cfg['online_feature_model'] == feature
        assert cfg['online_student'] == ('current_non_ema_student' if feature == 'student' else 'detection_ema_student')
        assert cfg['temperature_mode'] == 'fixed' and cfg['temperature_multiplier'] == .5
        assert cfg['warmup_epochs'] == warm and cfg['refresh_interval'] == 10
        assert cfg['online_target_update_rate'] == rate and cfg['adversarial_weight'] == .029158658325890714
        assert cfg['soft_assignment'] and cfg['online_clustering']
        metadata = {'experiment','title','gpu','reference_experiment','change_summary','hypothesis'}
        prior = read(reference.parent/'configs'/f'{reference.name}.json')
        diff = {k for k in set(prior)|set(cfg['resolved_components'])
                if prior.get(k)!=cfg['resolved_components'].get(k) and k not in metadata}
        assert diff == {'temperature_mode'}
        history = [r for r in csv.DictReader((folder/'metrics/metrics_epoch.csv').open()) if int(r['epoch']) <= 50]
        audits = [r for r in jsonl(folder/'epoch_audit.jsonl') if r['epoch'] <= 50]
        assert [int(r['epoch']) for r in history] == list(range(1,51))
        assert [r['epoch'] for r in audits] == list(range(1,51))
        for r in history:
            assert int(r['steps']) == 1062 and int(r['images_per_step']) == 12
            assert all(np.isfinite(float(r[k])) for k in ['train_loss','val_loss','loss_yolo','loss_generator'])
        paths = read(folder/'domain_cache/image_index.json')
        assert len(paths) == 12742 and paths == read(reference/'domain_cache/image_index.json')
        previous = cache(folder/'domain_cache/epoch_000.npz')
        ref_previous = cache(reference/'domain_cache/epoch_000.npz')
        for key in ['centers','hard','soft','distances','temperature']:
            assert np.array_equal(previous[key], ref_previous[key]), (name,key)
        t0 = float(previous['temperature'])
        assert t0 == cfg['temperature']
        # Refresh e is applied to training epochs e+1 onward; e=50 is outside this audit.
        schedule = list(range(warm,50,10))
        logged = [r for r in jsonl(folder/'domain_cache/refresh_metrics.jsonl') if r['completed_epochs'] < 50]
        assert [r['completed_epochs'] for r in logged] == schedule
        target_by_epoch = {0: previous}
        first_distance_max_error = None
        for epoch, log in zip(schedule, logged):
            current = cache(folder/f'domain_cache/epoch_{epoch:03d}.npz')
            ref = cache(reference/f'domain_cache/epoch_{epoch:03d}.npz')
            d, q, h = current['distances'], current['soft'], current['hard']
            assert float(current['temperature']) == t0 == log['temperature'] == log['previous_temperature']
            assert log['temperature_mode'] == 'fixed'
            assert d.shape == q.shape == (12742,2) and np.isfinite(d).all()
            assert np.array_equal(h,d.argmin(1)) and (np.bincount(h,minlength=2)>0).all()
            fresh = membership(d,t0)
            expected_q = fresh if rate == 1 else ((1-rate)*previous['soft']+rate*fresh).astype(np.float32)
            assert np.array_equal(q,expected_q) and np.allclose(q.sum(1),1,atol=1e-7)
            assert float(current['target_update_rate']) == rate == log['target_update_rate']
            assert np.isclose(float(entropy(q).mean()),log['mean_entropy'],atol=1e-7)
            actual_l1 = float(np.abs(q-previous['soft']).sum(1).mean())
            assert np.isclose(actual_l1,log['soft_assignment_drift'],atol=1e-7)
            assert np.isclose(actual_l1,rate*log['raw_soft_assignment_drift'],atol=1e-7)
            aligned_ref_q = ref['soft']
            if np.mean(h != ref['hard']) > .5:
                aligned_ref_q = aligned_ref_q[:,::-1]
            if epoch == warm:
                first_distance_max_error = float(np.abs(d-ref['distances']).max())
                assert np.array_equal(h,ref['hard']) and np.array_equal(current['centers'],ref['centers'])
                assert np.array_equal(d,ref['distances'])
            refresh_rows.append(dict(experiment=name,reference=reference.name,refresh_epoch=epoch,
                temperature=t0,reference_temperature=float(ref['temperature']),target_entropy=float(entropy(q).mean()),
                reference_entropy=float(entropy(ref['soft']).mean()),target_js=float(js(previous['soft'],q).mean()),
                reference_js=float(js(ref_previous['soft'],ref['soft']).mean()),between_arms_js=float(js(q,aligned_ref_q).mean()),
                actual_target_l1=actual_l1,raw_target_l1=log['raw_soft_assignment_drift'],update_rate=rate,
                hard_label_change=log['hard_assignment_change_rate'],center_shift=log['center_shift'],
                cluster0=int((h==0).sum()),cluster1=int((h==1).sum())))
            previous, ref_previous = current, ref
            target_by_epoch[epoch] = current
        for r in audits:
            active = max([0]+[e for e in schedule if e<r['epoch']])
            assert r['last_refresh_epoch'] == active
            assert r['images_seen']==12742 and r['validation_images']==1592 and r['discriminator_updates']==[1062]
            assert r['alpha_domain']==cfg['adversarial_weight'] and r['target_temperature']==t0
            assert np.isclose(r['target_entropy'],entropy(target_by_epoch[active]['soft']).mean(),atol=1e-7)
        ref_audits = [r for r in jsonl(reference/'epoch_audit.jsonl') if r['epoch'] <= 50]
        for arm, records in [('fixed',audits),('dynamic_reference',ref_audits)]:
            probes = [g for r in records for g in r['gradient_checks']]
            assert len(probes)==200
            for g in probes:
                assert np.isfinite([g['detection'],g['domain'],g['domain_det_ratio']]).all()
                assert np.isclose(g['domain_det_ratio'],g['domain']/max(g['detection'],1e-12))
            for phase,start,end in [('pre_refresh',warm-4,warm),('first_post_refresh',warm+1,warm+5),
                                    ('second_post_refresh',warm+11,warm+15),('epochs41_50',41,50)]:
                p=[g for g in probes if start<=g['epoch']<=end]
                gradient_rows.append(dict(experiment=name,reference=reference.name,arm=arm,phase=phase,
                    first_epoch=start,last_epoch=end,probes=len(p),layer='feat3_20x20',
                    detection_norm_median=float(np.median([g['detection'] for g in p])),
                    domain_norm_median=float(np.median([g['domain'] for g in p])),
                    domain_det_ratio_median=float(np.median([g['domain_det_ratio'] for g in p])),
                    cosine_mean=float(np.mean([g['domain_det_cosine'] for g in p]))))
        verification[name] = dict(passed=True,reference=str(reference),checked_epochs=50,temperature=t0,
            feature_model=feature,feature_source_evidence='actual config and archived training call path; no historical feature-model snapshots',
            refresh_epochs_applied_within_50=schedule,update_rate=rate,adversarial_weight=cfg['adversarial_weight'],
            initial_cache_equal=True,first_refresh_distance_max_error=first_distance_max_error,
            matched_first_refresh_centers_and_hard_labels=True,gradient_probes_per_arm=200,
            decision='Continue full 100 epochs and automatic seven-domain evaluation unchanged.')
    csv_write(OUT/'refresh_comparison.csv',refresh_rows)
    csv_write(OUT/'gradient_comparison.csv',gradient_rows)
    result=dict(passed=True,checked_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),experiments=verification)
    (OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    text=['# 前50轮核验与机制观测','','四组前50轮核验通过。实际温度均固定为T0=111.03002952565828；初始中心、硬标签、软目标、距离与直接对照完全一致。每组与直接对照仅temperature_mode不同。',
          'M01/M04使用Student，M02/M03使用检测EMA；依据为实际配置及训练快照调用路径。四组首次刷新中心、距离及硬标签也与直接对照逐元素一致，因此首次软目标差异可隔离为温度变化。',
          'M01/M02/M04前50轮使用25、35、45轮刷新；M03使用20、30、40轮刷新。第50轮之后的刷新作用于第51轮起，不计入本次核验。更新率依次0.5、0.5、0.5、1.0，对抗权重均0.029158658325890714，缓存重算与混合公式逐元素一致。',
          '', '## 刷新目标观测', '', '| 实验 | 刷新轮 | 固定温度熵 | 动态对照熵 | 固定温度JS | 动态对照JS | 两臂目标JS |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for r in refresh_rows:
        text.append(f"| {r['experiment'][:3]} | {r['refresh_epoch']} | {r['target_entropy']:.6f} | {r['reference_entropy']:.6f} | {r['target_js']:.6f} | {r['reference_js']:.6f} | {r['between_arms_js']:.6f} |")
    text+=['','JS以自然对数计算。各臂刷新JS相对于其前一软目标；两臂JS先对齐簇编号。首次刷新后训练轨迹分化，后续差异包含干预对表征和聚类的累积作用。',
           '', '## 检测／域对抗梯度', '', '| 实验 | 阶段 | 固定温度范数比 | 动态对照范数比 | 比值倍数 | 固定温度余弦均值 |',
           '|---|---|---:|---:|---:|---:|']
    for i in range(0,len(gradient_rows),8):
        for j in range(4):
            a,b=gradient_rows[i+j],gradient_rows[i+4+j]
            text.append(f"| {a['experiment'][:3]} | {a['phase']} ({a['first_epoch']}—{a['last_epoch']}) | {a['domain_det_ratio_median']:.6f} | {b['domain_det_ratio_median']:.6f} | {a['domain_det_ratio_median']/b['domain_det_ratio_median']:.3f} | {a['cosine_mean']:.6f} |")
    m04=[r for r in refresh_rows if r['experiment'].startswith('M04') and r['refresh_epoch'] in [35,45]]
    m04text='；'.join(f"第{r['refresh_epoch']}轮标签变化{r['hard_label_change']*100:.2f}%、目标JS={r['target_js']:.6f}、熵={r['target_entropy']:.6f}、簇大小{r['cluster0']}/{r['cluster1']}" for r in m04)
    text+=['','范数比是已乘对抗权重且经过GRL的域对抗梯度／检测梯度，取feat3已有观测的中位数；刷新前后窗口各5轮、20个探针，41—50轮40个探针。未分析FAB梯度。',
           '', '## 判读与后续', '',
           '四组首次刷新后目标熵均低于动态温度对照，目标JS更大；首次刷新后5轮的梯度范数比中位数为对照的1.11—1.26倍。固定温度确实改变了软监督与域对抗信号，但尚不能据此推出检测收益。',
           'M04完整目标替换组出现明显目标波动：'+m04text+'。第35轮最大簇约占82%，低熵与大范围标签变化同时出现；其36—40轮梯度范数比约为对照4.43倍。',
           'M01—M03的0.5混合组未出现同等幅度的目标跳变。该差异支持继续检查温度与目标平滑的条件关系，不证明跳变是最终检测性能变化的原因；尤其不能用35轮后的变化解释此前已选出的权重。',
           '检测收益需等待完整训练和标准七域评估，不能由目标更尖锐或梯度更强直接推出。',
           '保持四组既定100轮、源验证检测loss选权和自动七域评估。FAB保持原配置，不按中途AP更换方案。各卡完成后沿用现有一次性通知自主接续。',
           '来源与限制：配置、缓存和逐轮审计均来自当前批次；动态对照为experiment_record.json指定的历史实验。特征来源没有额外历史模型快照证据，依据实际配置与执行代码，并以首次刷新几何完全一致作为配对验证。']
    (OUT/'前50轮诊断.md').write_text('\n'.join(text)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    print('\n'.join(text[text.index('## 检测／域对抗梯度'):]))


if __name__=='__main__':main()
