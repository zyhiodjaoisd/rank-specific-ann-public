"""Run from any working directory. Official PVLDB template is vendored under paper/."""
from pathlib import Path
import subprocess,re
R=Path(__file__).resolve().parents[1]
import subprocess,sys
subprocess.run([sys.executable,'-B',str(R/'tools/check_scnet8.py')],check=True)
subprocess.run([sys.executable,'-B',str(R/'tools/check_figures.py')],check=True)
P=R/'paper'
w=R/'work'
w.mkdir(exist_ok=True)
for i,cmd in enumerate(['pdflatex','bibtex','pdflatex','pdflatex','pdflatex']):
    argv=[cmd,'main'] if cmd=='bibtex' else [cmd,'-interaction=nonstopmode','-halt-on-error','main.tex']
    log=w/f'tex{i}.log'
    with log.open('wb') as f:
        p=subprocess.run(argv,cwd=P,stdout=f,stderr=subprocess.STDOUT)
    if p.returncode:raise RuntimeError(log.read_text(errors='replace')[-1350:])
log=(P/'main.log').read_text(errors='replace')
print('\n'.join(l for l in log.splitlines() if any(x in l for x in ('Overfull','undefined','multiply defined','Output written','Rerun','LaTeX Warning:'))))
if re.search('undefined references|undefined citations|Overfull|multiply defined',log):raise SystemExit(1)

subprocess.run([sys.executable,'-B',str(R/'tools/check_boundaries.py')],check=True)

subprocess.run([sys.executable,'-B',str(R/'tools/check_transfer.py')],check=True)

subprocess.run([sys.executable,'-B',str(R/'tools/check_scaling.py')],check=True)
subprocess.run([sys.executable,'-B',str(R/'tools/check_counters.py')],check=True)
subprocess.run([sys.executable,'-B',str(R/'checks/placement/verify.py')],check=True)
subprocess.run([sys.executable,'-B',str(R/'tools/check_submission.py')],check=True)
