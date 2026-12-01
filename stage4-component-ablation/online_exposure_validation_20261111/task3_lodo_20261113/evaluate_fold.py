"""Evaluate only source-locked fold checkpoints using the frozen seven-domain protocol."""
import argparse
import sys
from pathlib import Path
import torch
from common import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--label', required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT/'source_snapshot'))
    from new_experiments.component_ablation.bootstrap import setup
    setup(ROOT/'source_snapshot')
    state = torch.load(args.checkpoint, map_location='cpu')
    ema = args.output.parent/(args.output.name+'_ema.pth')
    torch.save(state['ema'], ema)
    del state
    sys.argv = ['evaluate', '--weights', str(ema), '--output', str(args.output), '--experiment', args.label]
    from new_experiments.component_ablation.evaluation import main as evaluate
    evaluate()


if __name__ == '__main__':
    main()
