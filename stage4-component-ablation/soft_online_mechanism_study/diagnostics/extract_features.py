"""Extract source-training feat1/feat2 statistics from saved detection EMA weights."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', required=True)
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    folder = Path(json.loads((ROOT/'experiment_paths.json').read_text())[args.experiment])
    snapshot = folder.parent/'source_snapshot'
    sys.path.insert(0, str(snapshot))
    from nets.yolo import YoloBody
    from new_experiments.component_ablation.latent_domain import StyleImages

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.manual_seed(11)
    np.random.seed(11)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    paths = json.loads((folder/'domain_cache/image_index.json').read_text())
    assert len(paths) == 12742
    out = ROOT/'results/features'/args.experiment
    out.mkdir(parents=True, exist_ok=True)
    (out/'image_index.json').write_text(json.dumps(paths)+'\n')
    model = YoloBody([640,640],4,'s',pretrained=False).cuda().eval()
    loader = DataLoader(StyleImages(paths), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True,
                        generator=torch.Generator().manual_seed(11))
    best_epoch = json.loads((folder/'best_checkpoint.json').read_text())['epoch']
    for name, checkpoint, epoch in [('best_ema','best_epoch_weights.pth',best_epoch),
                                     ('last_ema','last_epoch_weights.pth',100)]:
        started = time.monotonic()
        model.load_state_dict(torch.load(folder/checkpoint,map_location='cpu'),strict=True)
        chunks1, chunks2 = [], []
        with torch.inference_mode():
            for step, images in enumerate(loader):
                x = images.cuda(non_blocking=True)
                b = model.backbone
                f1 = b.dark3(b.dark2(b.stem(x)))
                f2 = b.dark4(f1)
                assert tuple(f1.shape[1:]) == (128,80,80) and tuple(f2.shape[1:]) == (256,40,40)
                chunks1.append(torch.cat([f1.mean((2,3)),f1.std((2,3),correction=1)],1).cpu().numpy())
                chunks2.append(torch.cat([f2.mean((2,3)),f2.std((2,3),correction=1)],1).cpu().numpy())
                if step % 100 == 0:
                    print(args.experiment,name,min((step+1)*args.batch_size,len(paths)),len(paths),flush=True)
        a, b = np.concatenate(chunks1), np.concatenate(chunks2)
        assert a.shape == (12742,256) and b.shape == (12742,512)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        np.save(out/f'{name}_feat1.npy',a)
        np.save(out/f'{name}_feat2.npy',b)
        metadata = dict(experiment=args.experiment,checkpoint=str(folder/checkpoint),epoch=epoch,
            weights='detection_ema',source_snapshot=str(snapshot),samples=len(paths),
            image_index=str(out/'image_index.json'),feature_shapes=[list(a.shape),list(b.shape)],
            preprocessing='RGB; BICUBIC resize640; float32 /255; channel mean/std correction=1',
            scaler='none; raw statistics',gpu=os.environ['CUDA_VISIBLE_DEVICES'],
            seconds=time.monotonic()-started,torch_version=torch.__version__,numpy_version=np.__version__,
            historical_refresh_reconstruction=False)
        (out/f'{name}_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (out/'completion.json').write_text(json.dumps(dict(experiment=args.experiment,checkpoints=2,images_per_checkpoint=len(paths)))+'\n')
    print('COMPLETE',args.experiment,flush=True)


if __name__ == '__main__':
    main()
