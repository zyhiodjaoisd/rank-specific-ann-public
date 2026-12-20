from core import *
check()
files=['inputs.lock.json','build_scan.py','scan_note.md','reference.py','structure.py','expand_all.py','summarize.py','run.py','wiki_encoder.py','wiki_ties.py']
assert not (p/'analysis.lock.json').exists()
commit(p/'analysis.lock.json',{f:sha(p/f) for f in files})
