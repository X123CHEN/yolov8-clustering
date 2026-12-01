"""Preserve complete epoch states and record actual target-version exposure."""
import json
import os
from pathlib import Path
import random
import numpy as np
import torch


def records(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []


def append(path, value):
    with path.open('a') as f:
        f.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n')


class ExposureTrace:
    def __init__(self, folder, components, config):
        self.folder=Path(folder)
        self.components=components
        self.config=config
        self.epochs=self.folder/'epochs'
        self.epochs.mkdir(exist_ok=True)
        self.events=records(self.folder/'effective_refresh_events.jsonl')
        self.current_record={}
        self.last_center=max([e['completed_epochs'] for e in self.events if e['kind']=='center_refit'],default=0)
        self.last_target=max([e['completed_epochs'] for e in self.events],default=0)
        self.existing_snapshots=(self.folder/'refresh_snapshots').exists()

    def save_boundary(self, epoch, phase, scope):
        if self.existing_snapshots:
            return
        from utils.comparison_training import atomic_save
        folder=self.folder/'refresh_states'
        folder.mkdir(exist_ok=True)
        cache=scope['cache']
        state=dict(epoch=epoch,phase=phase,model=scope['model'].state_dict(),
             ema=scope['ema'].ema.state_dict(),ema_updates=scope['ema'].updates,
             optimizer=scope['optimizer'].state_dict(),
             discriminators=[d.state_dict() for d in scope['discriminators']],
             critic_optimizers=[o.state_dict() for o in scope['critic_opts']],
             best_val_loss=scope['best'],config=scope['config'],global_step=scope['global_step'],
             latent_domain=cache.state_dict(),fixed_scaler=dict(mean=cache.mean,scale=cache.scale),torch_rng=torch.get_rng_state(),
             cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=np.random.get_state(),
             python_rng=random.getstate(),loader_generator_rng=scope['generator'].get_state())
        atomic_save(state,folder/f'epoch_{epoch:03d}_{phase}.pt')

    def start_epoch(self, epoch, scope):
        cache=scope['cache']
        if cache is not None and not (self.folder/'initial_scaler.npz').exists():
            np.savez(self.folder/'initial_scaler.npz',mean=cache.mean,scale=cache.scale)
        center=int(cache.last_refresh_epoch) if cache else 0
        target=int(scope.get('last_assignment_epoch',center)) if cache else 0
        if center!=self.last_center:
            event=dict(kind='center_refit',completed_epochs=center,first_training_epoch=epoch,
                  center_refitted=True,soft_targets_used=bool(scope['soft']),
                  supervision='soft_q' if scope['soft'] else 'hard_label',
                  target_update_rate=self.components.get('online_target_update_rate',1.),
                  center_update_rate=self.components.get('center_update_rate',1.),
                  feature_model=self.components.get('online_feature_model','student'),
                  scaler_refitted=False,global_step=scope['global_step'])
            self.events.append(event);append(self.folder/'effective_refresh_events.jsonl',event)
        elif target!=self.last_target:
            event=dict(kind='assignment_only',completed_epochs=target,first_training_epoch=epoch,
                  center_refitted=False,soft_targets_used=bool(scope['soft']),
                  supervision='soft_q' if scope['soft'] else 'hard_label',global_step=scope['global_step'])
            self.events.append(event);append(self.folder/'effective_refresh_events.jsonl',event)
        self.last_center,self.last_target=center,target
        centers=[e for e in self.events if e['kind']=='center_refit']
        mature=centers[2]['first_training_epoch']+9 if len(centers)>=3 else None
        self.current_record=dict(epoch=epoch,center_version=center,target_version=target,
              center_refits_exposed=len(centers),target_updates_exposed=len(self.events),
              assignment_only_updates_exposed=sum(e['kind']=='assignment_only' for e in self.events),
              mature_start=mature,mature_eligible=bool(mature and epoch>=mature),
              first_global_step=scope['global_step'],supervision='soft_q' if scope['soft'] else 'hard_label',
              domain_weight=scope['domain_weight'],FAB_initial_group_preserved=True)

    def archive_epoch(self, epoch, scope):
        source=self.folder/'training_state.pt'
        target=self.epochs/f'epoch_{epoch:03d}.pt'
        if target.exists():
            raise FileExistsError(target)
        os.link(source,target)
        selected=json.loads((self.folder/'best_checkpoint.json').read_text())
        if int(selected['epoch'])==epoch:
            alias=self.folder/'best_training_state.pt'
            temporary=self.folder/'best_training_state.link'
            os.link(target,temporary)
            os.replace(temporary,alias)
        row=dict(self.current_record)
        row.update(source_val_loss=scope['val_loss'],source_val_map50=scope['map50'],
                   optimizer_steps=scope['steps'],last_global_step=scope['global_step'],
                   complete_epoch=not bool(scope['args'].smoke_steps),
                   checkpoint=str(target),bytes=target.stat().st_size)
        append(self.folder/'checkpoint_exposure.jsonl',row)
        if epoch==50 and not scope['args'].smoke_steps:
            (self.folder/'epoch050_saved.json').write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n')
