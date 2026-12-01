"""Run the frozen T02/M04 training loop against one isolated source-country fold."""
import argparse
import csv
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(ROOT/'source_snapshot'))
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--fold', required=True, choices=['India', 'Japan', 'United_States'])
    args, remaining = parser.parse_known_args()
    private = ROOT/'folds'/args.fold/'project'
    import utils.comparison_training as shared
    shared.ROOT = private
    import new_experiments.kway_domain.cluster_index as index

    def audit_source_labels():
        _, _, _, _, records, owners, val, _ = shared.prepare_data('latent_unique')
        artifact = private/'stage0-latent_domain_analysis/results/final_cluster_labels.csv'
        rows = list(csv.DictReader(artifact.open()))
        assert {r['image_path']: int(r['latent_domain']) for r in rows} == owners
        assert all(r['country'] != args.fold and r['split'] == 'train' for r in rows)
        assert set(owners.values()) == {0, 1}
        return dict(images=len(records), validation_images=len(val), coverage=1.,
                    artifact=str(artifact), heldout=args.fold, K=2, source_only=True)

    index.audit_source_labels = audit_source_labels
    import component_config
    for name in ['T02_soft_fixed_adv2', 'M04_student25_r100_fixedT']:
        component_config.EXPERIMENTS[name]['primary_metric'] = 'source_internal_val_loss'
    sys.argv = ['train_fold']+remaining
    from new_experiments.component_ablation.training import main as train
    train()


if __name__ == '__main__':
    main()
