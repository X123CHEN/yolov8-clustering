"""Run the selected-checkpoint source audit inside the final processing chain."""
from datetime import datetime
import os
import subprocess
import sys

from common import ROOT, read, write
from condition_usage_audit.report import summarize


def ensure_selected_audit():
    folder = ROOT / 'model_validation/C01_online_class_conditional'
    trained = read(folder / 'completion.json')
    assert trained['epochs_completed'] == 100 and not trained['smoke_test']
    assert read(ROOT / 'condition_usage_audit/implementation_verification.json')['passed']
    output = ROOT / 'condition_usage_audit/selected_best'
    if not (output / 'completion.json').exists():
        # The existing controller's policy checks processes, users, memory and utilization.
        from continuation_controller import idle_gpu
        gpu = idle_gpu()
        command = [sys.executable, str(ROOT / 'condition_usage_audit/source_sensitivity.py')]
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=str(gpu), CUBLAS_WORKSPACE_CONFIG=':4096:8',
                   OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
        log = ROOT / 'logs/condition_usage_selected_best.log'
        with log.open('a') as stream:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            record = dict(time=datetime.now().isoformat(), pid=process.pid, gpu=gpu, command=command,
                          log=str(log), gpu_prelaunch_record=str(ROOT / 'model_validation/launch_checks.jsonl'))
            write(ROOT / 'launches/condition_usage_selected_best.json', record)
            code = process.wait()
        if code:
            raise RuntimeError(f'Condition usage audit exited {code}; see {log}')
    done = read(output / 'completion.json')
    assert done['complete'] and not done['smoke_check'] and done['source_only']
    assert done['checkpoint_epoch'] == read(folder / 'best_checkpoint.json')['epoch']
    assert done['checkpoint'] == str(folder / 'best_training_state.pt')
    assert done['original_objective_loss_and_gradient_match']
    summarize(output)
    policy_path = ROOT / 'autonomous_execution_policy.json'
    policy = read(policy_path)
    for item in policy['pending_source_diagnostics']:
        if item['name'] == 'condition_usage_selected_best':
            item.update(status='complete', completion=str(output / 'completion.json'),
                        report=str(output / '诊断结果.md'))
    write(policy_path, policy)
    return done
