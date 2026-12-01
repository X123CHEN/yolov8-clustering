from pathlib import Path
import sys
snapshot = Path(sys.argv.pop(1))
sys.path.insert(0, str(snapshot))
from new_experiments.stage3_soft_online.bootstrap import setup
setup(snapshot)
from new_experiments.component_ablation.training import main
main()
