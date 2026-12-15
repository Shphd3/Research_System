"""Keep one of the four existing GPU workers available for the micro comparisons."""
import json
from pathlib import Path
import subprocess
import time
from dispatch_e04 import RUN, CODE, worker

def main():
    queue=RUN/'queue'
    parent=json.loads((queue/'01z-micro-reserved.claim/claim.json').read_text())
    root=RUN/'results/micro_pilot'
    while len(list(root.glob('*/complete.json')))<21:
        if (queue/'CLOSE').exists():return
        for task in sorted(queue.glob('2*-micro-bind-*.task')):
            claim=task.with_suffix('.claim')
            try:claim.mkdir()
            except FileExistsError:continue
            args=json.loads(task.read_text())
            record={**parent,'task':task.stem,'argv':args,'task_start':worker.now()}
            worker.save(claim/'claim.json',record)
            print('Started',record['task'],record['lane'],flush=True)
            with (RUN/'telemetry'/(task.stem+'.log')).open('a',buffering=1) as fp:
                result=subprocess.run(args,cwd=CODE,stdout=fp,stderr=subprocess.STDOUT)
            record.update(exit=result.returncode,end=worker.now())
            worker.save(task.with_suffix('.ok' if result.returncode==0 else '.failed'),record)
            print('Finished',record['task'],record['exit'],flush=True)
            if result.returncode:raise RuntimeError('Micro task failed: '+task.stem)
            break
        else:
            if list(queue.glob('2*-micro-bind-*.failed')):return
            time.sleep(3)

if __name__=='__main__':main()
