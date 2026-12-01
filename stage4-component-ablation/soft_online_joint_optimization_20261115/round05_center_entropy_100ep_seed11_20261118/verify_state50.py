"""Audit the saved 50-epoch state independently of current training progress."""
import csv
import json
import math
from pathlib import Path
import numpy as np
import torch

suite = Path(__file__).resolve().parent


def main():
    results = []
    for path in sorted((suite/'configs').glob('*.json')):
        config = json.loads(path.read_text());folder = suite/config['experiment']
        with (folder/'metrics/metrics_epoch.csv').open() as stream:
            metrics = list(csv.DictReader(stream))[:50]
        state = torch.load(folder/'epoch_050_state.pt',map_location='cpu')
        assert state['epoch'] == 50 and state['global_step'] == state['ema_updates'] == 53100
        assert {int(v['step']) for o in state['critic_optimizers'] for v in o['state'].values()} == {53100}
        assert [int(r['epoch']) for r in metrics] == list(range(1,51))
        assert all(int(r['steps']) == 1062 for r in metrics)
        assert all(math.isfinite(float(r[k])) for r in metrics for k in
                   ['train_loss','val_loss','loss_yolo','loss_triplet','loss_critic','loss_generator'])
        assert all(torch.isfinite(v).all() for v in state['model'].values() if torch.is_floating_point(v))
        assert state['latent_domain']['last_refresh_epoch'] == max(range(config['online_warmup_epochs'],50,10))
        assert state['latent_domain']['temperature'] == 111.03002952565828
        assert state['config']['resolved_components'] == config
        assert state['config']['alpha_domain'] == config['adversarial_weight']
        assert state['config']['online_target_update_rate'] == .5
        assert state['latent_domain']['center_temperature_ratio']==config['online_center_temperature_ratio']
        audits = [json.loads(x) for x in (folder/'epoch_audit.jsonl').read_text().splitlines()][:50]
        assert len(audits) == 50
        assert all(a['alpha_domain'] == config['adversarial_weight'] and
                   a['discriminator_updates'] == [1062] and a['images_seen'] == 12742 and
                   a['target_temperature'] == 111.03002952565828 for a in audits)
        fits = []
        for epoch in range(config['online_warmup_epochs'],50,10):
            fit = json.loads((folder/f'domain_cache/soft_fit_{epoch:03d}.json').read_text())
            assert fit['temperature'] == 111.03002952565828*config['online_center_temperature_ratio']
            assert fit['converged'] and min(fit['soft_mass']) > 1 and fit['center_distance'] > 1e-3
            assert np.isfinite(fit['objective']).all() and max(np.diff(fit['objective'])) <= 1e-6
            fits.append(dict(epoch=epoch,iterations=fit['iterations'],objective_start=fit['objective'][0],
                             objective_end=fit['objective'][-1],center_distance=fit['center_distance']))
        with np.load(folder/f"domain_cache/epoch_{max(range(config['online_warmup_epochs'],50,10)):03d}.npz") as cache:
            assert np.array_equal(state['latent_domain']['soft'],cache['soft'])
            assert float(cache['temperature']) == 111.03002952565828
            assert float(cache['center_temperature_ratio']) == config['online_center_temperature_ratio']
            assert float(cache['center_fit_temperature']) == 111.03002952565828*config['online_center_temperature_ratio']
        minimum = min(metrics,key=lambda r:float(r['val_loss']))
        results.append(dict(experiment=config['experiment'],optimizer_steps=53100,ema_updates=53100,
                            critic_steps=53100,best_epoch=int(minimum['epoch']),
                            best_val_loss=float(minimum['val_loss']),
                            epoch50_val_loss=float(metrics[-1]['val_loss']),
                            adversarial_weight=config['adversarial_weight'],target_update_rate=.5,
                            supervision_temperature=111.03002952565828,
                            center_temperature_ratio=config['online_center_temperature_ratio'],
                            center_fit_temperature=111.03002952565828*config['online_center_temperature_ratio'],
                            selected_effective_refreshes=sum(e<int(minimum['epoch']) for e in range(config['online_warmup_epochs'],50,10)),
                            fits=fits))
        del state
    cache_audit = json.loads((suite/'checks/epoch050_audit.json').read_text())
    assert cache_audit['passed']
    assert all(r['max_target_formula_error'] == 0 and r['refresh_epochs'] == list(range(json.loads((suite/'configs'/f"{r['experiment']}.json").read_text())['online_warmup_epochs'],50,10))
               for r in cache_audit['results'])
    result = dict(passed=True,epoch=50,results=results,target_cache_audit='epoch050_audit.json')
    (suite/'checks/epoch050_state_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    lines = ['# 第50轮核验','',
             '四组保存的第50轮完整状态、逐轮记录及各自前三次刷新缓存核验通过。每组Student、检测EMA、域头Adam均完成53100次更新。loss和参数均有限。', '',
             '|实验|累计更新次数|拟合温度|监督温度|第50轮源验证loss|前50轮源选best轮|best有效刷新次数|',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in results:
        lines.append(f"|{r['experiment'].split('_')[0]}|53100|{r['center_fit_temperature']:.7f}|{r['supervision_temperature']:.7f}|{r['epoch50_val_loss']:.6f}|{r['best_epoch']}|{r['selected_effective_refreshes']}|")
    lines += ['', '监督温度固定111.03002952565828；拟合温度分别为0.75/1.25倍T0，25/35/45刷新正确。目标混合r=0.5，12次缓存公式最大误差为0；12次软中心优化均收敛且目标逐步不增。',
              '四组对抗权重均为0.029158658325890714，与逐轮实际alpha_domain及完整状态一致。',
              '保持最低源验证loss选权规则，按各自刷新时点记录实际目标生效；完成100轮后如实报告机制暴露。',
              '本次训练状态正常，继续原100轮训练及自动标准七域评估。下一次检查为100轮评估完成或真实异常。', '']
    (suite/'checks/epoch050_核验.md').write_text('\n'.join(lines))
    print(json.dumps(result,ensure_ascii=False))


if __name__ == '__main__':
    main()
