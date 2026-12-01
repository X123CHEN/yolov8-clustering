"""Complete C09 source features, fixed probes and verification using finished weights."""
from datetime import datetime
import os
from worker import ROOT,FOLDER,NAME,PYTHON,STATS,run,notify
from common import read,write


def main():
    assert read(FOLDER/'completion.json')['epochs_completed']==100
    evaluation=read(FOLDER/'testing/completion.json')
    assert evaluation['images']==9433 and evaluation['domains_completed']==7
    assert read(ROOT/'source_protocol.json')['same_protocol_as_direct_control']
    write(ROOT/'postprocessing_process.json',dict(pid=os.getpid(),started=datetime.now().isoformat(),training_restarted=False,evaluation_repeated=False))
    try:
        if not (ROOT/'features/C09/completion.json').exists():
            run('source_features',[PYTHON,str(ROOT/'extract_roi.py'),'--experiment','C09'],gpu=True)
        if not (ROOT/'results/probes/C09/completion.json').exists():
            run('source_probes',[STATS,str(ROOT/'analyze_features.py'),'--experiment','C09'])
        if not (ROOT/'final_verification.json').exists():
            run('final_verification',[PYTHON,str(ROOT/'verify_report.py')])
        assert read(ROOT/'final_verification.json')['passed']
        write(ROOT/'status.json',dict(phase='complete',complete=True,finished=datetime.now().isoformat(),report=str(ROOT/'实验结果.md')))
        notify('completion','C09完成100轮、七域与源特征探针，核验和实验结果.md已生成。分析C08/C09原图像域头优化频次直接对照及M04/T02参照，依据源证据自主选择下一项机制，先查已有任务避免重复。')
    except Exception as error:
        write(ROOT/'status.json',dict(phase='failed',complete=False,error=str(error),time=datetime.now().isoformat()))
        notify('postprocessing_failed',f'C09后处理接续中断：{error}。保留已完成训练、七域和源产物，修复后仅接续缺失步骤。')
        raise


if __name__=='__main__':main()
