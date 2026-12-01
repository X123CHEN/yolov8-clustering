"""Run the approved three-model TTA evaluations sequentially on free GPU0."""
import csv,fcntl,io,json,os,subprocess,time
from pathlib import Path
from datetime import datetime
S=Path(__file__).resolve().parent
PYTHON='/data4/czh/anaconda3/envs/yolo_dg/bin/python'
CODEX='/data4/czh/.vscode-server/extensions/openai.chatgpt-26.1007.21434-linux-x64/bin/linux-x86_64/codex'
THREAD='01a1a5e5-e65f-7770-97c1-ea9bfc15230b'
def read(p):return json.loads(p.read_text())
def write(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def notify(label,message):
 p=S/'launch_logs'/f'notification_{label}.json'
 if p.exists() and read(p)['returncode']==0:return
 result=subprocess.run([CODEX,'queue','--thread',THREAD,'--message',f'TTA评估后台通知。批次目录：{S}。先读项目AGENTS.md和本批实验计划.md。'+message+'用户已确认512/640/768×正常/水平翻转六视图、统一类别NMS方案，仅GPU0顺序评估T02/T25/T19。核验七域9433张和既有best检测EMA及协议，汇总原无TTA/TTA的七域、源三域、未见四域和各域指标，并给出最终结果。不扩大TTA网格，不覆盖旧结果。现有机制训练继续。'],capture_output=True,text=True)
 write(p,dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
def available(tag):
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True)
 ps=subprocess.check_output(['ps','-eo','user,pid,ppid,args'],text=True)
 with (S/'launch_logs'/f'{tag}_gpu_before.txt').open('a') as f:f.write(datetime.now().astimezone().isoformat()+'\n'+gpu+'\n'+apps+'\n'+ps+'\n')
 card=next(row for row in csv.reader(io.StringIO(gpu)) if row[0].strip()=='0')
 return int(card[2])<100 and int(card[3])==0 and card[1].strip() not in apps
lock=(S/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert read(S/'verification.json')['passed']
state=read(S/'status.json');mapping=read(S/'experiment_paths.json')
def update(phase,tag=None,**extra):
 state.update(phase=('running' if tag and phase=='complete' else phase),worker_pid=os.getpid(),updated_at=datetime.now().astimezone().isoformat())
 if tag:
  state['current_experiment']=tag;state['jobs'][tag].update(phase=phase,**extra)
 write(S/'status.json',state)
 subprocess.run([PYTHON,str(S/'report.py')],cwd=S,check=True)
try:
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0',CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1')
 for tag,path in mapping.items():
  if state['jobs'][tag]['phase']=='complete':continue
  ready=available(tag)
  if not ready:
   time.sleep(2);ready=available(tag)
  while not ready:
   update('waiting_gpu',tag);notify('waiting_'+tag,f'{tag}尚未开始，GPU0被占用；后台等待释放后自动接续，其他用户任务不受影响。');time.sleep(60);ready=available(tag)
  output=S/'results'/tag/'testing';output.parent.mkdir(exist_ok=True)
  command=[PYTHON,'-u','-m','new_experiments.component_ablation.evaluate','--weights',str(Path(path)/'best_epoch_weights.pth'),'--output',str(output),'--experiment',tag,'--seed','11']
  started=time.monotonic()
  with (S/'launch_logs'/f'{tag}_evaluation.log').open('xb',buffering=0) as f:
   p=subprocess.Popen(command,cwd=S/'source_snapshot',env=env,stdout=f,stderr=subprocess.STDOUT)
   update('testing',tag,child_pid=p.pid);code=p.wait();assert code==0,(tag,code)
  done=read(output/'completion.json');actual=read(output/'evaluation_config.json');old=read(S/'baseline'/f'{tag}.json')['evaluation']
  assert done['images']==9433 and done['domains_completed']==7 and not done['smoke_test']
  for key in ['confidence_mode','confidence','nms_iou','score_threshold','input_shape','letterbox','phi','classes','coordinates','domains']:assert actual[key]==old[key],(tag,key)
  assert actual['tta'] and actual['tta_scales']==[512,640,768] and actual['tta_horizontal_flip'] and actual['tta_views']==6
  update('complete',tag,elapsed_s=time.monotonic()-started,child_pid=None)
 update('complete');write(S/'completion.json',dict(complete=True,models=list(mapping),images_per_model=9433,tta_views=6,gpu=0))
 notify('completion','三组均已完成六视图TTA和七域评估。核验测试结果.md、comparison.csv和per_domain_comparison.csv并向用户给出最终对照结果。')
except Exception as error:
 update('failed',state.get('current_experiment'),error=repr(error));notify('failed',f'TTA任务出现失败：{error!r}。检查日志并修复真实问题，保留已完成模型及有效产物后继续测试。');raise
