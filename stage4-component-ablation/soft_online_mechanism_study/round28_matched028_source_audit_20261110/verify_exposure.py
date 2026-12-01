"""Verify that C10's formal selected EMA predates assignment-only feedback."""
import gc
from pathlib import Path
import torch
from common import ROOT,read,write


def main():
    torch.set_num_threads(2);cfg=read(ROOT/'diagnosis_config.json');run=Path(cfg['checkpoint']).parents[1]
    best=read(run/'best_checkpoint.json');assert best['epoch']==26
    selected=torch.load(run/'best_training_state.pt',map_location='cpu');before=torch.load(run/'refresh_snapshots/epoch_026_before.pt',map_location='cpu');weights=torch.load(run/'best_epoch_weights.pth',map_location='cpu')
    assert selected['last_assignment_epoch']==before['last_assignment_epoch']==25
    assert selected['epoch']==before['epoch']==26 and selected['global_step']==before['global_step']==26*1062
    assert all(torch.equal(selected['ema'][k],before['ema'][k]) and torch.equal(selected['ema'][k],weights[k]) for k in weights)
    del selected,before,weights;gc.collect()
    write(ROOT/'formal_exposure_verification.json',dict(passed=True,formal_selected_epoch=26,last_target_version=25,assignment_only_feedback_begins_epoch=27,formal_selected_EMA_matches_saved_pre_assignment026_EMA=True,formal_AP_is_not_exposed_assignment_effect=True,matched_source_checkpoint=cfg['checkpoint'],matched_source_epoch=28,unseen_AP_evaluations=0))
    print('EXPOSURE_VERIFIED',flush=True)


if __name__=='__main__':main()
