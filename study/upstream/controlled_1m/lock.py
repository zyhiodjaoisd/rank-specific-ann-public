from core import *
assert not (p/'inputs.lock.json').exists()
names=['prepare.py','encode.py','core.py','build.py','config.json','input.json','tokens.json','rows.json','gold.npy','mixed_q.npy','fp32_q.npy','encoded/stack.json','protocol.md','../revision_eab_v6/kit/live/titles.py','../revision_eab_v6/kit/live/path_expand.py','../revision_eab_v6/kit/live/common.py']
assert read(p/'encoded/stack.json')['script']==sha(p/'encode.py')
commit(p/'inputs.lock.json',{s:sha(p/s) for s in names})
check();print(peak())

