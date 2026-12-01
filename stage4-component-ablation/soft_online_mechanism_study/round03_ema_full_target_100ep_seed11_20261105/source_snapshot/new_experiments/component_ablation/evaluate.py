"""Run the fixed standard seven-domain evaluator against project data."""
from pathlib import Path
from new_experiments.component_ablation.bootstrap import setup


if __name__ == '__main__':
    setup(Path(__file__).resolve().parents[2])
    from new_experiments.component_ablation.evaluation import main
    main()
