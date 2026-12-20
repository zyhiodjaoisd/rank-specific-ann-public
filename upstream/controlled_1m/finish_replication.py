"""Run only once the paired build queue has succeeded."""
from core import *
import subprocess
d=p/'paired'
check()
assert 'ALL BUILDS COMPLETE' in (d/'run.log').read_text()
for name,h in read(d/'frozen.json').items():assert sha(p/name)==h,name
for s in cfg['seeds']:
    user=d/f's{s}'
    if s!=11:assert (user/'check_ABCDE.done.json').exists()
    os.environ['PAIRSEED']=str(s)
    subprocess.run([sys.executable,'-B','-u','posting_replay.py'],check=True,cwd=p)
for name,args in [('analyze',[])]+[('verify',[str(s)]) for s in cfg['seeds']]:
    subprocess.run([sys.executable,'-B','-u',str(d/(name+'.py')),*args],check=True,cwd=p)
log('PASS RESULT CHECKS')
