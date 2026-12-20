from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parents[1]
entries=json.loads((root/'manifest.json').read_text(encoding='utf8'))
for name,want in entries.items():
    with (root/name).open('rb') as f: got=hashlib.file_digest(f,'sha256').hexdigest()
    if got!=want:raise ValueError(name)
print('PASS archive SHA-256',len(entries))
