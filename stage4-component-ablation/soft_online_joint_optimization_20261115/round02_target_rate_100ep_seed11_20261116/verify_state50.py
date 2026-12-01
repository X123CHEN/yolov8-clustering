"""Audit the saved 50-epoch state independently of current training progress."""
import csv
import json
import math
from pathlib import Path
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
        assert state['latent_domain']['last_refresh_epoch'] == 45
        assert state['latent_domain']['temperature'] == 111.03002952565828
        assert state['config']['resolved_components'] == config
        minimum = min(metrics,key=lambda r:float(r['val_loss']))
        results.append(dict(experiment=config['experiment'],optimizer_steps=53100,ema_updates=53100,
                            critic_steps=53100,best_epoch=int(minimum['epoch']),
                            best_val_loss=float(minimum['val_loss']),
                            epoch50_val_loss=float(metrics[-1]['val_loss'])))
        del state
    cache_audit = json.loads((suite/'checks/epoch050_audit.json').read_text())
    assert cache_audit['passed']
    assert all(r['max_target_formula_error'] == 0 and r['refresh_epochs'] == [25,35,45]
               for r in cache_audit['results'])
    result = dict(passed=True,epoch=50,results=results,target_cache_audit='epoch050_audit.json')
    (suite/'checks/epoch050_state_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    lines = ['# 第50轮核验','',
             '四组保存的第50轮完整状态、逐轮记录及25/35/45轮刷新缓存核验通过。每组Student、检测EMA、域头Adam均完成53100次更新。loss和参数均有限。', '',
             '|实验|累计更新次数|第50轮源验证loss|前50轮源选best轮|best源验证loss|',
             '|---|---:|---:|---:|---:|']
    for r in results:
        lines.append(f"|{r['experiment'].split('_')[0]}|53100|{r['epoch50_val_loss']:.6f}|{r['best_epoch']}|{r['best_val_loss']:.9f}|")
    lines += ['', '温度固定为111.03002952565828，最后生效刷新为45轮。目标混合r=0.25/0.75与各自缓存公式一致，最大误差为0。',
              '本记录核验第50轮状态；完整100轮结果另见最终报告。', '']
    (suite/'checks/epoch050_核验.md').write_text('\n'.join(lines))
    print(json.dumps(result,ensure_ascii=False))


if __name__ == '__main__':
    main()
