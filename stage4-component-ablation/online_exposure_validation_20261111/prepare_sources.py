"""Copy frozen recipes and add only complete-state preservation and exposure records."""
from pathlib import Path
import difflib
import shutil
from common import ROOT, read, write


def main():
    manifest=read(ROOT/'experiment_manifest.json')
    for tag in read(ROOT/'locked_cohort.json')['reproduce']:
        item=manifest[tag]
        source=Path(item['original_source'])
        target=ROOT/'sources'/tag
        if (target/'source_changes.patch').exists():
            continue
        shutil.copytree(source,target,ignore=shutil.ignore_patterns('__pycache__','*.pyc'),symlinks=True)
        shutil.copy2(ROOT/'exposure_trace.py',target/'exposure_trace.py')
        file=target/'new_experiments/component_ablation/training.py'
        old=file.read_text()
        text=old.replace('def main():','from exposure_trace import ExposureTrace\n\n\ndef main():',1)
        needle='    for epoch in range(starting_epoch, epochs):'
        assert text.count(needle)==1,tag
        text=text.replace(needle,'    _exposure = ExposureTrace(save, components, config)\n'+needle,1)
        lines=text.splitlines()
        result=[]
        for line in lines:
            if 'refresh_time = cache.refresh(' in line:
                indent=line[:len(line)-len(line.lstrip())]
                result.append(indent+"_exposure.save_boundary(epoch, 'before', locals())")
                result.append(line)
                result.append(indent+"_exposure.save_boundary(epoch, 'after', locals())")
            else:
                result.append(line)
        text='\n'.join(result)+'\n'
        needle='        started = time.time()'
        assert text.count(needle)==1,tag
        text=text.replace(needle,'        _exposure.start_epoch(epoch + 1, locals())\n'+needle,1)
        needle='torch_rng=torch.get_rng_state(),'
        assert needle in text,tag
        pos=text.rfind(needle)
        text=text[:pos]+'fixed_scaler=dict(mean=cache.mean, scale=cache.scale) if cache else None, loader_generator_rng=generator.get_state(), exposure_record=dict(_exposure.current_record), source_validation_loss=val_loss, '+text[pos:]
        needle='    history.writer.close()'
        assert text.count(needle)==1,tag
        text=text.replace(needle,'        _exposure.archive_epoch(epoch + 1, locals())\n'+needle,1)
        text=text.replace("        if selected_as_best:\n            import shutil\n            shutil.copy2(save / 'training_state.pt', save / 'best_training_state.pt')\n",'')
        file.write_text(text)
        (target/'source_changes.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),text.splitlines(True),fromfile=str(source/'new_experiments/component_ablation/training.py'),tofile=str(file))))
        write(target/'recipe_source.json',dict(original_source=str(source),original_run=item['original_run'],
              experiment=item['name'],changes='complete states every epoch + actual exposure records; training losses/targets/data/scheduler unchanged'))
    print('FROZEN_RECIPES_PREPARED',flush=True)


if __name__=='__main__':
    main()
