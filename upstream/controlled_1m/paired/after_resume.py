"""Continue immediately after the serial queue, with the pre-resume log kept verbatim."""
from pathlib import Path
import sys, time, subprocess
p=Path(__file__).resolve().parent.parent
d=p/'paired'
for wait in range(1440):
    if (d/'resume.err').stat().st_size:
        raise RuntimeError('Inspect paired/resume.err')
    if b'ALL BUILDS COMPLETE' in (d/'resume.log').read_bytes():break
    time.sleep(5)
else:raise TimeoutError('Build queue incomplete')
assert (d/'s37/check_ABCDE.done.json').exists()
initial=(d/'initial.log').read_bytes()
tail=(d/'resume.log').read_bytes()
assert (d/'run.log').read_bytes() in (initial,initial+tail)
(d/'combined.tmp').write_bytes(initial+tail)
(d/'combined.tmp').replace(d/'run.log')
subprocess.run([sys.executable,'-B','-u','finish_replication.py'],cwd=p,check=True)

