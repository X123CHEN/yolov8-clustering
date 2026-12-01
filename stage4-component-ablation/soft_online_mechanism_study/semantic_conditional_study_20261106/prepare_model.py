"""Freeze M04 source and add the single supported conditional ROI mechanism."""
import difflib
import json
from pathlib import Path
import shutil

from common import ROOT, experiments, read, write


NAME='C01_online_class_conditional'


def main():
    assert read(ROOT/'feature_analysis_completion.json')['all_complete']
    assert (ROOT/'fab_online_consistency_audit.md').exists()
    suite=ROOT/'model_validation'
    source=experiments()['M04'].parent/'source_snapshot'
    target=suite/'source_snapshot'
    suite.mkdir(exist_ok=True)
    assert not target.exists()
    shutil.copytree(source,target,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(ROOT/'class_conditional.py',target/'new_experiments/component_ablation/class_conditional.py')
    original=read(experiments()['M04']/'run_config.json')['resolved_components']
    config={**original, 'experiment':NAME,'title':'M04加共享类别条件ROI域对抗','gpu':5,
        'reference_experiment':'M04_student25_r100_fixedT',
        'change_summary':'仅增加共享类别条件ROI域对抗；原图像域对抗、FAB及刷新配置保留',
        'hypothesis':'同类别域偏移具有类别依赖，条件ROI约束可能改善边缘对齐',
        'conditional_enabled':True,'conditional_adversarial_weight':0.0}
    baseline={**original,'experiment':'check_m04_baseline','gpu':5,'conditional_enabled':False,'conditional_adversarial_weight':0.0}
    zero={**config,'experiment':'check_conditional_zero'}
    for cfg in [config,baseline,zero]:
        write(suite/'configs'/f"{cfg['experiment']}.json",cfg)
    with (target/'component_config.py').open('a') as f:
        f.write('\nEXPERIMENTS.update('+repr({c['experiment']:c for c in [config,baseline,zero]})+')\n')
    path=target/'new_experiments/component_ablation/training.py'
    text=path.read_text()
    def replace(old,new):
        nonlocal text
        assert text.count(old)==1,old[:80]
        text=text.replace(old,new,1)
    replace('from component_config import DEFAULT_EXPERIMENT, EVALUATION, EXPERIMENTS, resolve',
        'from new_experiments.component_ablation.class_conditional import ConditionalROIDiscriminator, conditional_roi_loss, mined_records\n'
        'from component_config import DEFAULT_EXPERIMENT, EVALUATION, EXPERIMENTS, resolve')
    replace('    pg0, pg1, pg2 = [], [], []',
        "    conditional_enabled = components.get('conditional_enabled', False)\n"
        "    conditional_weight = components.get('conditional_adversarial_weight', 0.)\n"
        "    conditional_head, conditional_optimizer = None, None\n"
        "    if conditional_enabled:\n"
        "        with torch.random.fork_rng(devices=[0]):\n"
        "            torch.manual_seed(args.seed + 200)\n"
        "            conditional_head = ConditionalROIDiscriminator().cuda()\n"
        "        conditional_optimizer = torch.optim.Adam(conditional_head.parameters(), lr=components['critic_lr'], betas=tuple(components['critic_betas']))\n"
        '    pg0, pg1, pg2 = [], [], []')
    replace('    if args.smoke_steps and not args.resume:\n',
        "    config.update(conditional_enabled=conditional_enabled, conditional_adversarial_weight=conditional_weight,\n"
        "                  conditional_feature='feat3 GT ROI channel mean', conditional_head='concat GT onehot; 516-128-2 LeakyReLU shared MLP',\n"
        "                  conditional_reduction='mean ROI CE per image, mean across batch images, empty image contributes zero',\n"
        "                  conditional_head_parameters=sum(p.numel() for p in conditional_head.parameters()) if conditional_head is not None else 0,\n"
        "                  refresh_snapshots='full Student/EMA/discriminators/optimizers/RNG/cache before and after refresh')\n"
        "    config['trainable_parameters'] += config['conditional_head_parameters']\n"
        "    config['total_training_parameters'] += config['conditional_head_parameters']\n"
        '    if args.smoke_steps and not args.resume:\n')
    replace("        model.load_state_dict(state['model'])", 
        "        if previous.get('conditional_enabled', False) != conditional_enabled or previous.get('conditional_adversarial_weight', 0.) != conditional_weight:\n"
        "            raise ValueError('Resume conditional mechanism mismatch')\n"
        "        if conditional_enabled:\n"
        "            conditional_head.load_state_dict(state['conditional_head'])\n"
        "            conditional_optimizer.load_state_dict(state['conditional_optimizer'])\n"
        "        model.load_state_dict(state['model'])")
    replace('    epochs = args.smoke_epochs if args.smoke_steps else args.epochs',
        "    snapshot_root = save / 'refresh_snapshots'\n"
        "    snapshot_root.mkdir(exist_ok=True)\n"
        "    if cache is not None:\n"
        "        np.savez_compressed(snapshot_root / 'fixed_scaler.npz', mean=cache.mean, scale=cache.scale)\n"
        "    def refresh_snapshot(epoch, phase):\n"
        "        value = dict(epoch=epoch, phase=phase, model=model.state_dict(), ema=ema.ema.state_dict(), ema_updates=ema.updates,\n"
        "            optimizer=optimizer.state_dict(), discriminators=[d.state_dict() for d in discriminators],\n"
        "            critic_optimizers=[o.state_dict() for o in critic_opts], config=config, global_step=global_step,\n"
        "            conditional_head=conditional_head.state_dict() if conditional_enabled else None,\n"
        "            conditional_optimizer=conditional_optimizer.state_dict() if conditional_enabled else None,\n"
        "            latent_domain=cache.state_dict(), source_validation_loss=history.val_loss[-1] if history.val_loss else None,\n"
        "            best_val_loss=best, torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),\n"
        "            numpy_rng=np.random.get_state(), python_rng=random.getstate())\n"
        "        atomic_save(value, snapshot_root / f'epoch_{epoch:03d}_{phase}.pt')\n"
        "    epochs = args.smoke_epochs if args.smoke_steps else args.epochs")
    replace("            refresh_time = cache.refresh(feature_model, epoch, args.batch_size, args.num_workers)['refresh_time_s']", 
        "            refresh_snapshot(epoch, 'before')\n"
        "            refresh_time = cache.refresh(feature_model, epoch, args.batch_size, args.num_workers)['refresh_time_s']\n"
        "            refresh_snapshot(epoch, 'after')\n"
        "            import shutil\n"
        "            shutil.copy2(cache.folder / 'current_style_features.npy', snapshot_root / f'epoch_{epoch:03d}_source_features.npy')\n"
        "            shutil.copy2(cache.folder / 'current_kmeans.npz', snapshot_root / f'epoch_{epoch:03d}_kmeans.npz')")
    replace("        images_seen, steps, anchors = 0, 0, 0", 
        "        images_seen, steps, anchors = 0, 0, 0\n"
        "        conditional_loss_sum, conditional_rois = 0., 0\n"
        "        conditional_class_counts = [0] * 4")
    replace('            outputs = model(images)',
        "            if conditional_enabled:\n"
        "                conditional_head.train()\n"
        "                conditional_optimizer.zero_grad(set_to_none=True)\n"
        '            outputs = model(images)')
    replace("            total = components['detection_weight'] * detection + domain_weight * adversarial + triplet_weight * triplet", 
        "            conditional = outputs[5].sum() * 0\n"
        "            conditional_stats = dict(rois=0, class_counts=[0]*4)\n"
        "            if conditional_enabled and conditional_weight > 0:\n"
        "                conditional, conditional_stats = conditional_roi_loss(conditional_head, outputs[5], targets, adv_targets, grl_coeff)\n"
        "            total = components['detection_weight'] * detection + domain_weight * adversarial + triplet_weight * triplet\n"
        "            if conditional_enabled and conditional_weight > 0:\n"
        "                total = total + conditional_weight * conditional\n"
        "            conditional_loss_sum += float(conditional.detach()) * n\n"
        "            conditional_rois += conditional_stats['rois']\n"
        "            conditional_class_counts = [a+b for a,b in zip(conditional_class_counts, conditional_stats['class_counts'])]\n"
        "            if steps == 0 and (refresh_time > 0 or args.smoke_steps):\n"
        "                record = dict(epoch=epoch+1, refresh_epoch=cache.last_refresh_epoch, image_indices=image_indices.tolist(),\n"
        "                    targets=targets.detach().cpu().tolist(), initial_domains=domains.cpu().tolist(),\n"
        "                    online_hard=adv_hard.cpu().tolist(), online_soft=adv_targets.detach().cpu().tolist(), scales={})\n"
        "                for layer, feature in [('feat3', outputs[5]), ('feat2', outputs[6])]:\n"
        "                    record['scales'][layer] = dict(actual_initial_pools=mined_records(feature, targets, domains),\n"
        "                        hypothetical_online_pools=mined_records(feature, targets, adv_hard))\n"
        "                atomic_json(snapshot_root / f'epoch_{epoch+1:03d}_first_batch_triplets.json', record)")
    replace("for key, value in [('detection', detection), ('fab', triplet_weight * triplet), ('domain', domain_weight * adversarial)]:", 
        "for key, value in [('detection', detection), ('fab', triplet_weight * triplet), ('domain', domain_weight * adversarial), ('conditional', conditional_weight * conditional)]:")
    replace('                del gradients',
        "                for left, right in [('conditional','detection'), ('conditional','domain'), ('conditional','fab')]:\n"
        "                    if norms[left] > 0 and norms[right] > 0:\n"
        "                        norms[left+'_'+right+'_cosine'] = float((gradients[left]*gradients[right]).sum()/(norms[left]*norms[right]))\n"
        '                del gradients')
    replace('                discriminator_updates[0] += 1',
        "                discriminator_updates[0] += 1\n"
        "            if conditional_enabled:\n"
        "                conditional_optimizer.step()")
    replace("        audit['label_samples'] = samples", 
        "        audit['label_samples'] = samples\n"
        "        audit.update(conditional_loss=conditional_loss_sum/images_seen, conditional_weight=conditional_weight,\n"
        "                     conditional_rois=conditional_rois, conditional_class_counts=conditional_class_counts)")
    replace("                         optimizer=optimizer.state_dict(), discriminators=[d.state_dict() for d in discriminators],", 
        "                         optimizer=optimizer.state_dict(),\n"
        "                         conditional_head=conditional_head.state_dict() if conditional_enabled else None,\n"
        "                         conditional_optimizer=conditional_optimizer.state_dict() if conditional_enabled else None,\n"
        "                         discriminators=[d.state_dict() for d in discriminators],")
    replace('        if val_loss < best:', '        selected_as_best = val_loss < best\n        if selected_as_best:')
    replace("                         scheduler=dict(kind='cos', epochs=args.epochs, lr=lr, min_lr=min_lr)), save / 'training_state.pt')", 
        "                         scheduler=dict(kind='cos', epochs=args.epochs, lr=lr, min_lr=min_lr)), save / 'training_state.pt')\n"
        "        if selected_as_best:\n"
        "            import shutil\n"
        "            shutil.copy2(save / 'training_state.pt', save / 'best_training_state.pt')")
    path.write_text(text)
    patch=[]
    for rel in ['component_config.py','new_experiments/component_ablation/training.py']:
        patch.extend(difflib.unified_diff((source/rel).read_text().splitlines(True),(target/rel).read_text().splitlines(True),fromfile='M04/'+rel,tofile='C01/'+rel))
    (suite/'source_changes.patch').write_text(''.join(patch))
    write(suite/'preparation.json',dict(reference=str(experiments()['M04']),source_reference=str(source),
        source_snapshot=str(target),new_module='new_experiments/component_ablation/class_conditional.py',
        name=NAME,status='awaiting source-only weight calibration and implementation checks'))
    print(suite)


if __name__=='__main__':main()
