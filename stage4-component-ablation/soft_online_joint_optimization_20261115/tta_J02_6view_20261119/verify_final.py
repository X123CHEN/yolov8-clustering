"""Check the complete seven-domain partition, predictions, protocol and reported deltas."""
import math
from pathlib import Path
from common import SUITE,read,write
from report import rows,METRICS


def main():
    manifest = read(SUITE/'run_manifest.json');state = read(SUITE/'status.json')
    assert state['phase']=='complete' and read(SUITE/'verification.json')['passed']
    original = Path(manifest['run']);baseline_config = read(SUITE/'baseline/evaluation_config.json')
    assert read(original/'best_checkpoint.json')==read(SUITE/'baseline/best_checkpoint.json')
    assert read(original/'best_checkpoint.json')['epoch']==30
    baseline = {r['domain']:r for r in rows(SUITE/'baseline/summary.csv')}
    assert baseline=={r['domain']:r for r in rows(original/'testing/summary.csv')}
    actual = {};source_folder = {}
    for gpu,selected in manifest['assignments'].items():
        assert state['jobs'][gpu]['phase']=='complete'
        shard = SUITE/'shards'/f'gpu{gpu}';config = read(shard/'evaluation_config.json');done = read(shard/'completion.json')
        assert config['domains']==selected and config['weights']==manifest['weights']==baseline_config['weights']
        assert config['gpu']==state['jobs'][gpu]['gpu_uuid'] and config['seed']==11
        assert config['strict_load'] and config['smoke_limit']==0
        for key in ['confidence_mode','confidence','nms_iou','score_threshold','input_shape','letterbox','phi','classes','coordinates']:
            assert config[key]==baseline_config[key],(gpu,key)
        assert config['tta'] and config['tta_scales']==[512,640,768] and config['tta_horizontal_flip']
        assert config['tta_views']==6 and config['tta_merge']==manifest['tta']['merge']
        items = rows(shard/'summary.csv')
        assert set(r['domain'] for r in items)==set(selected)
        assert done['domains_completed']==len(selected) and not done['smoke_test']
        assert done['images']==sum(int(r['images']) for r in items)
        for row in items:
            domain = row['domain'];assert domain not in actual
            actual[domain] = row;source_folder[domain] = shard/domain
    assert set(actual)==set(manifest['domains']) and sum(int(r['images']) for r in actual.values())==9433
    domain_comparison = {r['domain']:r for r in rows(SUITE/'per_domain_comparison.csv')}
    for domain,row in actual.items():
        folder = source_folder[domain];metrics = read(folder/'metrics.json')
        ids = (Path(manifest['project'])/'datasets/RDD2022'/domain/'ImageSets/Main/test_all.txt').read_text().split()
        assert len(ids)==len(set(ids))==int(row['images'])==int(baseline[domain]['images'])
        for sub in ['ground-truth','detection-results']:
            assert {p.stem for p in (folder/sub).glob('*.txt')}==set(ids)
            assert {p.stem for p in (original/'testing'/domain/sub).glob('*.txt')}==set(ids)
        for metric,section,key in [('voc_map50','voc','map50'),('coco_map50','coco','map50'),('coco_map50_95','coco','map50_95')]:
            old = float(baseline[domain][metric]);new = float(row[metric]);reported = domain_comparison[domain]
            assert math.isfinite(new) and abs(metrics[section][key]-new)<1e-12
            assert abs(float(reported[f'baseline_{metric}'])-old)<1e-12
            assert abs(float(reported[f'tta_{metric}'])-new)<1e-12
            assert abs(float(reported[f'{metric}_delta_pp'])-100*(new-old))<1e-10
        assert abs(sum(x['ap50'] for x in metrics['voc']['per_class'].values())/4-float(row['voc_map50']))<1e-12
    comparison = {r['split']:r for r in rows(SUITE/'comparison.csv')}
    for split,selected in [('all7',manifest['domains']),('source3',manifest['domains'][:3]),('target4',manifest['domains'][3:])]:
        for metric in METRICS:
            old = sum(float(baseline[d][metric]) for d in selected)/len(selected)
            new = sum(float(actual[d][metric]) for d in selected)/len(selected)
            assert abs(float(comparison[split][f'baseline_{metric}'])-old)<1e-12
            assert abs(float(comparison[split][f'tta_{metric}'])-new)<1e-12
            assert abs(float(comparison[split][f'{metric}_delta_pp'])-100*(new-old))<1e-10
    result = dict(passed=True,images=9433,domains=7,selected_epoch=30,tta_views=6,
                  source_weight=manifest['weights'],standard_protocol_fields_match=True,
                  prediction_ids_match=True,aggregate_deltas_recomputed=True)
    write(SUITE/'final_verification.json',result)
    return result


if __name__=='__main__':
    print(main())
