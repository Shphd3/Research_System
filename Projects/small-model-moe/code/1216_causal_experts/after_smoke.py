"""Continue an interrupted smoke batch, then train exactly the configuration that passed."""
from continue_local import *
def recover(tag,split='dev'):
    source=tag+'smoke'
    relaunch(source,None)
    d=ROOT/tag
    if not d.exists():
        base=ROOT/source
        d.mkdir()
        shutil.copytree(base/'src',d/'src')
        argv=shlex.split((d/'src/argv.txt').read_text())
        assert argv[3]==str(base) and '--smoke' in argv
        argv[3]=str(d)
        argv.remove('--smoke')
        (d/'src/argv.txt').write_text(shlex.join(argv)+'\n')
        sp.run(['bash','-ec','sha256sum -- *.py *.sh *.md *.txt > code.sha256'],cwd=d/'src',check=True)
        save(d/'continuation.json',dict(source=base.name,sha=sha(base/'src/code.sha256'),changed=['output','smoke']))
    relaunch(tag,split)
if __name__=='__main__':recover(sys.argv[1])

