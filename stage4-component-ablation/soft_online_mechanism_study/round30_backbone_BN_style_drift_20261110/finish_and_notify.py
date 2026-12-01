"""Generate the finite source decomposition report and notify this research thread once."""
from datetime import datetime
from pathlib import Path
import subprocess,time
from common import ROOT,read,write


def notify(label,message):
    path=ROOT/'notifications'/f'{label}.json'
    if path.exists() and read(path).get('returncode')==0:return
    text=(f'潜在域骨干归一化源诊断后台通知。批次目录：{ROOT}。先读项目AGENTS.md、本批实验计划.md及源语义研究自动接续执行约定。'+message+
          ' 用户授权自主接续，GPU仅用启动前确认空闲的0/1/4/5，不抢占。保持100轮seed11、最低源验证检测loss选检测EMA、标准单视图七域；禁止补选未见AP，不扩无依据日程/频次网格，FAB保持。等待期间不轮询模型。')
    cli='/data4/czh/.vscode-server/extensions/openai.chatgpt-26.1007.21434-linux-x64/bin/linux-x86_64/codex'
    r=subprocess.run([cli,'queue','--thread','01a1a5e5-e65f-7770-97c1-ea9bfc15230b','--message',text],capture_output=True,text=True);write(path,dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr,message=text))


def main():
    try:
        cases=list(read(ROOT/'diagnosis_config.json')['cross_cases'])
        while True:
            pending=[name for name in cases if not (ROOT/name/'completion.json').exists()]
            if not pending:break
            for name in pending:
                launch=read(ROOT/'launches'/f'{name}.json')
                try:state=Path(f"/proc/{launch['pid']}/stat").read_text().split()[2]
                except FileNotFoundError:raise RuntimeError(f'{name} exited without completion; see logs/{name}.log')
                if state=='Z':raise RuntimeError(f'{name} exited without completion; see logs/{name}.log')
            time.sleep(10)
        p=subprocess.run(['/data4/czh/anaconda3/envs/yolo_dg/bin/python',str(ROOT/'report.py')],cwd=ROOT)
        if p.returncode:raise RuntimeError('report.py failed')
        notify('completion','C10固定中心26→27轮骨干权重/BN运行统计交叉提取完成，实际两组缓存已复用，未改正式训练。核验诊断结果.md、case_summary.csv、geometry_and_targets.csv和paired_association_changes.csv，结合round28同28轮源探针与round29语义轨迹，区分权重/运行统计及交互。只有源结果支持才登记参考归一化等单项机制，不直接把country代理变化当检测收益或启用Teacher；先查已有任务避免重复。')
    except Exception as error:
        write(ROOT/'failure.json',dict(error=str(error),time=datetime.now().isoformat()));notify('failed',f'骨干归一化源诊断中断：{error}。保留已完成实际/交叉特征，只修复缺失步骤。');raise


if __name__=='__main__':main()
