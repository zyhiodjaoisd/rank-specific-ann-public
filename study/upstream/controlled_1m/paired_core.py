from core import *
base=out
paired=p/'paired'
seed=int(os.environ['PAIRSEED'])
assert seed in cfg['seeds']
out=paired/f's{seed}'
out.mkdir(exist_ok=True)
physical=base if seed==11 else out
if seed!=11:
    cfg['seed']=seed
    cfg['rng']=dict(level=seed,shuffle=17120000+seed,pqsample=seed,pqinit=seed)
def audit():
    check()
    for n,d in read(paired/'frozen.json').items():
        assert sha(p/n)==d,n
audit()
