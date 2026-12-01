"""Exercise distinct image/ROI targets with an archived source-feature fixture."""
import os
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
SNAPSHOT=ROOT/'source_snapshot'
sys.path.insert(0,str(SNAPSHOT))
from new_experiments.component_ablation.bootstrap import setup
setup(SNAPSHOT)
from new_experiments.component_ablation import latent_domain,training
import json
reference=json.loads((ROOT/'study_reference.json').read_text())
fixture=Path(reference['C01_run'])/'refresh_snapshots/epoch_025_source_features.npy'
expected=json.loads((ROOT/'image_index.json').read_text())
def saved_source_features(student,paths,batch_size,workers):
    assert list(paths)==expected
    values=np.load(fixture)
    assert values.shape==(12742,256)
    print('TARGET_ROUTING_SOURCE_FEATURE_FIXTURE',fixture,flush=True)
    return values.copy()
latent_domain.extract_style_features=saved_source_features
training.main()
