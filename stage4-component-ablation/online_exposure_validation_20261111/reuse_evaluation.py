"""Reuse predictions only when EMA tensors and the registered test protocol match."""
from pathlib import Path
import torch
from common import ROOT, read, write


def reuse(tag,checkpoint,output):
    manifest=read(ROOT/'experiment_manifest.json')
    original=Path(manifest[tag]['original_run'])
    source=Path(manifest[tag]['original_source'])
    canonical=Path(manifest['M04']['original_source'])
    for name in ['nets/yolo.py','nets/backbone.py','new_experiments/component_ablation/standard_utils_bbox.py']:
        if (source/name).read_bytes()!=(canonical/name).read_bytes():
            return False
    options=[(original/'best_epoch_weights.pth',original/'testing'),
             (original/'last_epoch_weights.pth',ROOT/'epoch100_retest'/tag)]
    payload=torch.load(checkpoint,map_location='cpu')
    current=payload['ema']
    base_config=read(ROOT/'epoch100_retest'/tag/'evaluation_config.json')
    for weights,evaluation in options:
        if not weights.exists() or not (evaluation/'completion.json').exists():
            continue
        done=read(evaluation/'completion.json')
        if done['images']!=9433 or done.get('smoke_test'):
            continue
        cfg=read(evaluation/'evaluation_config.json')
        keys=['confidence','nms_iou','score_threshold','confidence_mode','input_shape','letterbox','tta','classes','domains','coordinates','test_list_sha256','seed']
        if any(cfg.get(k)!=base_config.get(k) for k in keys):
            continue
        previous=torch.load(weights,map_location='cpu')
        same=current.keys()==previous.keys() and all(current[k].dtype==previous[k].dtype and torch.equal(current[k],previous[k]) for k in current)
        if same:
            write(Path(output)/'reused_evaluation.json',dict(complete=True,evaluation=str(evaluation),
                 requested_checkpoint=str(checkpoint),reference_weights=str(weights),EMA_tensor_values_and_dtypes_identical=True,
                 protocol_and_test_lists_match=True,reason='same locked model and test protocol; avoid repeated inference'))
            return True
    return False
