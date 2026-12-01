"""Lock source-loss selections before evaluating any new test predictions."""
from pathlib import Path
import os
from common import ROOT, read, write, csv_rows, jsonl, csv_write


def select(tag):
    manifest=read(ROOT/'experiment_manifest.json')
    item=manifest[tag]
    run=ROOT/'reproductions'/tag/item['name']
    assert read(run/'completion.json')['epochs_completed']==100
    metrics=csv_rows(run/'metrics/metrics_epoch.csv')
    trace=jsonl(run/'checkpoint_exposure.jsonl')
    assert len(metrics)==len(trace)==100
    assert all((run/'epochs'/f'epoch_{e:03d}.pt').exists() for e in range(1,101))
    if item['online']:
        eligible=[r['epoch'] for r in trace if r['mature_eligible'] and r['complete_epoch']]
        starts=[('B',min(eligible))] if eligible else []
        assert not starts or starts[0][1]==item['mature_start']
    else:
        controls=read(ROOT/'locked_cohort.json')['reproduce']
        windows=sorted({manifest[t]['mature_start'] for t in controls if manifest[t]['online'] and
                        (tag=='T02' or not manifest[t]['soft'])})
        starts=[(f'B_time_matched_{start}',start) for start in windows]
    rows=[]
    for protocol,start in [('A',1)]+starts+[('epoch100',100)]:
        selected=min([r for r in metrics if int(r['epoch'])>=start],key=lambda r:float(r['val_loss']))
        epoch=int(selected['epoch'])
        checkpoint=run/'epochs'/f'epoch_{epoch:03d}.pt'
        detail=trace[epoch-1]
        rows.append(dict(experiment=tag,protocol=protocol,start_epoch=start,selected_epoch=epoch,
               source_val_loss=float(selected['val_loss']),checkpoint=str(checkpoint),
               center_refits_exposed=detail['center_refits_exposed'],target_updates_exposed=detail['target_updates_exposed'],
               target_version=detail['target_version'],new_test_metrics_used_for_selection=False))
    assert rows[0]['selected_epoch']==int(read(run/'best_checkpoint.json')['epoch'])
    output=ROOT/'reproductions'/tag/'checkpoint_selection.csv'
    csv_write(output,rows)
    write(ROOT/'reproductions'/tag/'selection_locked.json',dict(complete=True,rows=rows,
          complete_epoch_states=100,source_only_selection=True,FAB_preserved=True))
    return rows


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);select(p.parse_args().tag)
