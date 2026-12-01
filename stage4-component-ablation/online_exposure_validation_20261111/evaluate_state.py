"""Evaluate a locked EMA weight or the EMA field of a complete training state."""
import argparse
import os
import sys
from pathlib import Path
import torch
from common import ROOT, read


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tag',required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--epoch',type=int)
    args=parser.parse_args()
    if (args.output/'completion.json').exists():
        done=read(args.output/'completion.json')
        assert done['images']==9433 and not done['smoke_test']
        return
    manifest=read(ROOT/'experiment_manifest.json')
    source=Path(manifest['M04']['original_source'])
    sys.path.insert(0,str(source))
    from new_experiments.component_ablation.bootstrap import setup
    setup(source)
    path=args.checkpoint
    if path.suffix=='.pt':
        state=torch.load(path,map_location='cpu')
        if args.epoch is not None:
            assert state['epoch']==args.epoch,(path,state['epoch'],args.epoch)
        path=args.output.parent/(args.output.name+'_selected_ema.pth')
        path.parent.mkdir(parents=True,exist_ok=True)
        torch.save(state['ema'],path)
        del state
    from new_experiments.component_ablation.evaluation import main as evaluate
    sys.argv=['evaluate','--weights',str(path),'--output',str(args.output),'--experiment',args.tag]
    if args.limit:
        sys.argv+=['--limit',str(args.limit)]
    evaluate()


if __name__=='__main__':
    main()
