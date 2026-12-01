"""Resolve archived source-data paths for the shared hard-domain experiments."""
from pathlib import Path


def setup(snapshot):
    project = Path('/data4/czh/yolov8-cluster/yolov8-hard-clustering')

    class DataRoot(type(project)):
        def __truediv__(self, key):
            aliases = {
                'latent_domain_analysis/domain_splits': project / 'stage0-latent_domain_analysis/domain_splits',
                'latent_domain_analysis/results/final_cluster_labels.csv': project / 'stage0-latent_domain_analysis/results/final_cluster_labels.csv',
            }
            return aliases.get(str(key), project / key)

    import utils.comparison_training as training
    training.ROOT = DataRoot(project)
    training.EXPERT_ROOT = project.parent / 'yolov8-pretrain/results/expert_pretrain_20261004_200ep'
    import utils.comparison_evaluation as evaluation
    evaluation.ROOT = project
