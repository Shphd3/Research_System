"""Write a complete TensorBoard directory to worker-local temporary storage and atomically copy back.
Reads on the shared store are verified by checksum. The actual run keeps the persistent event files."""
from pathlib import Path
import tempfile,shutil,os
from natural_stream import sha
def stage(root,do):
    with tempfile.TemporaryDirectory(prefix='v5-logs-',dir='/tmp') as tmp:
        key=Path(tmp)
        do(key)
        parent=root/'tensorboard';parent.mkdir(exist_ok=True)
        for source in (key/'tensorboard').rglob('*'):
            target=parent/source.relative_to(key/'tensorboard')
            if source.is_dir():target.mkdir(exist_ok=True)
            else:
                assert not target.exists(),target
                s=target.with_name(target.name+'.copy')
                shutil.copyfile(source,s)
                assert sha(s)==sha(source)
                os.replace(s,target)
