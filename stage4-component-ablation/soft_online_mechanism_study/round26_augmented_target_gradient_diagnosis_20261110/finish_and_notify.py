"""Finish the finite source diagnostics and notify the existing research thread once."""
import os,subprocess,time
from pathlib import Path
from common import ROOT,read,write


def notify(label,message):
    path=ROOT/'notifications'/f'{label}.json'
    if path.exists() and read(path).get('returncode')==0:return
    cli='/data4/czh/.vscode-server/extensions/openai.chatgpt-26.1007.21434-linux-x64/bin/linux-x86_64/codex'
    text=(f'潜在域源诊断后台通知。批次目录：{ROOT}。先读项目AGENTS.md、本批实验计划.md及源语义研究自动接续执行约定。'+message+
          ' 用户授权自主持续推进，仅用启动前确认空闲的0/1/4/5，不抢占。保留100轮seed11、最低源验证检测loss选检测EMA、标准单视图七域；不使用未见AP选择训练机制、不扩无依据网格，FAB保持。完成事件分析，等待期间不轮询模型。')
    r=subprocess.run([cli,'queue','--thread','01a1a5e5-e65f-7770-97c1-ea9bfc15230b','--message',text],capture_output=True,text=True);write(path,dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr,message=text))


def main():
    try:
        while True:
            pending=[tag for tag in ['C08','C09'] if not (ROOT/tag/'completion.json').exists()]
            if not pending:break
            for tag in pending:
                launch=read(ROOT/'launches'/f'{tag}_paired_gradient.json');pid=launch['pid']
                try:state=Path(f'/proc/{pid}/stat').read_text().split()[2]
                except FileNotFoundError:raise RuntimeError(f'{tag} exited without completion; see logs/{tag}_paired_gradient.log')
                if state=='Z':raise RuntimeError(f'{tag} exited without completion; see logs/{tag}_paired_gradient.log')
            time.sleep(10)
        result=subprocess.run(['/data4/czh/anaconda3/envs/yolo_dg/bin/python',str(ROOT/'report.py')],cwd=ROOT)
        if result.returncode:raise RuntimeError('report.py failed')
        notify('completion','C08/C09同训练增强、train BN及同前向目标梯度诊断完成。先核验诊断结果.md、summary.csv和paired_batch_deltas.csv，结合round24参数/BN分解、round25增强目标敏感性及已完成C09，区分即时反事实和检测收益；仅在源证据支持时登记下一项机制，不扩头步数/lr网格，不因目标敏感直接启用可靠性加权或Teacher。检查已有任务避免重复。')
    except Exception as error:
        write(ROOT/'failure.json',dict(error=str(error)));notify('failed',f'增强源梯度诊断中断：{error}。保留已完成源产物，只修复缺失步骤。');raise


if __name__=='__main__':main()
