"""Run on the original local pilot. Never stages a server result."""
from pathlib import Path
import csv,sys
import import_server as gate
root=gate.R
data=root/'work/pilot/shared'
t,b,o=gate.validate(data,True)
try:gate.validate(data)
except ValueError as ex:
    if 'profile mismatch' not in str(ex):raise
    print('PASS local profile rejected for release')
else:raise RuntimeError('Pilot accepted')
p=root/'work'
(p/'pilot_only.tex').write_text(gate.render(t),encoding='utf-8')
(p/'pilot_note.txt').write_text('WSL PILOT ONLY. '+gate.paragraph(t,b,o).replace('dedicated run','WSL pilot'),encoding='utf-8')
print('PASS dry rendering outside the paper')

