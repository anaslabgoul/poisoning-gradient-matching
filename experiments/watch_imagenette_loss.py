"""Readable live loss view; never changes a model, poison or scheduler job."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import time


def display(line,epochs=80):
    try:
        row=json.loads(line)
    except (ValueError,TypeError):
        match=re.search(r'Iteration (\d+): Target loss is ([^,]+), Poison clean acc is (.+)',line)
        if match:
            return 'BREW  step {:3d}/250  matching loss={}  poison accuracy={}'.format(
                int(match[1])+1,match[2].strip(),match[3].strip())
        if any(word in line for word in ('Traceback','Error','Target Grad Norm','Checkpoint','requeue')):
            return line.strip()
        return None
    event=row.get('event')
    name=row.get('condition','')
    if event=='batch':
        return 'BATCH {:<18} epoch {:2d}/{}  images {:4d}/9469  CE={:.6f}'.format(
            name,row['epoch'],epochs,row['processed'],row['classification'])
    if event=='epoch':
        target=row.get('target') or {}
        return 'EPOCH {:<18} {:2d}/{}  mean CE={:.6f}  next LR={:.6g}  P(true)={:.4f}  P(attack)={:.4f}'.format(
            name,row['epoch'],epochs,row['classification'],row['next_lr'],
            target.get('true_probability',0),target.get('intended_probability',0))
    if event=='poison_restart_complete':
        return 'BREW  restart {}/8 complete  matching loss={:.6f}  elapsed={:.1f} min'.format(
            row['restart'],row['score'],row['seconds']/60)
    if event=='condition_started':
        return '\nSTART {}  seed={}  epoch={}\n'.format(name,row.get('seed',''),row.get('epoch',''))
    if event=='condition_complete':
        return '\nDONE {}  validation accuracy={:.2%}  target={}\n'.format(name,row['accuracy'],row.get('target'))
    if event=='ensemble_attack_settings':
        return '\nBREW  {} surrogates  pixel Adam LR={}  {}\n'.format(
            row['surrogate_count'],row['effective_adam_lr'],row['reduction'])
    if event=='attack_settings':
        return '\nBREW K={} tau={} batch={} initial Adam LR={}\n'.format(
            row['ensemble'],row['tau'],row['poison_batch'],row['effective_adam_lr'])
    return None


def mirror(root,destination):
    destination.mkdir(parents=True,exist_ok=True)
    for name in ('status.json','results.json','manifest.json','frozen.json','cases.json',
                 'source-ready.json','preflight.json','reused-source.json'):
        source=root/name
        if source.exists():
            temporary=destination/(name+'.loss-watch.tmp')
            shutil.copyfile(source,temporary)
            temporary.replace(destination/name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    parser.add_argument('--mirror')
    parser.add_argument('--once',action='store_true')
    parser.add_argument('--epochs',type=int,default=80)
    args=parser.parse_args()
    root=Path(args.output)
    command=['tail','-n','100']
    if not args.once:
        command+=['-F']
    command+=[str(root/'training.log')]
    print('Live losses: batch CE; epoch mean CE; brewing cosine matching loss (lower is better).',flush=True)
    print('Source: '+str(root/'training.log')+'\n',flush=True)
    if args.once:
        for line in subprocess.check_output(command,text=True).splitlines():
            value=display(line,args.epochs)
            if value: print(value,flush=True)
        return
    if args.mirror:
        mirror(root,Path(args.mirror))
    process=subprocess.Popen(command,stdout=subprocess.PIPE,text=True,bufsize=1)
    last_mirror=time.monotonic()
    try:
        for line in process.stdout:
            value=display(line,args.epochs)
            if value: print(value,flush=True)
            if args.mirror and time.monotonic()-last_mirror >= 20:
                mirror(root,Path(args.mirror)); last_mirror=time.monotonic()
    finally:
        process.terminate()
        process.wait()
        if args.mirror: mirror(root,Path(args.mirror))


if __name__=='__main__':
    main()
