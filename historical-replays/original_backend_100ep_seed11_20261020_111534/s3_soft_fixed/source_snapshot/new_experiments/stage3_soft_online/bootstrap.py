"""Run frozen stage-three modules against the archived source-data layout."""
import importlib
from pathlib import Path
import sys


def setup(snapshot):
    snapshot = Path(snapshot).resolve()
    project = Path('/data4/czh/yolov8-cluster/yolov8-hard-clustering')
    sys.path.insert(0, str(snapshot))

    class DataRoot(type(project)):
        def __truediv__(self, key):
            aliases = {
                'latent_domain_analysis/domain_splits': project/'stage0-latent_domain_analysis/domain_splits',
                'latent_domain_analysis/results/final_cluster_labels.csv': project/'stage0-latent_domain_analysis/results/final_cluster_labels.csv',
            }
            return aliases.get(str(key), project/key)

    import utils.comparison_training as training
    training.ROOT = DataRoot(project)
    training.EXPERT_ROOT = project.parent/'yolov8-pretrain/results/expert_pretrain_20261004_200ep'
    import utils.comparison_evaluation as evaluation
    evaluation.ROOT = project


def main(snapshot):
    setup(snapshot)
    module = sys.argv[1]
    sys.argv = [module] + sys.argv[2:]
    importlib.import_module(module).main()
