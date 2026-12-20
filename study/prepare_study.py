"""Optional offline preparation for holders of the authorized main-study supplement."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

PINS = {
    "pins.json": "0a507a99eedd7573696ca21ca003cec3e6c414c9a1ad6f62291b7ab037730013",
    "comparison.json": "054afd04dc01642d1adecd321e461c8635ddea0b2d0ffa71ecfaa24748eb7c62",
    "development.json": "d056e628c0008ae66658fff7b09b5ef8cf628773e883c95d9760e5888f6b36b1",
    "exclusions.json": "10d7e191d4a5c61c8f4babfc0567c805f935e7eb7ce77b607fc76dcb7ca9655f",
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("supplement", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("private", type=Path)
    a = parser.parse_args()
    root = Path(__file__).resolve().parent
    raw, out, supplement = a.raw.resolve(), a.private.resolve(), a.supplement.resolve()
    for x, y in [(root,out),(raw,out),(raw,root),(root,supplement),(out,supplement)]:
        if x.is_relative_to(y) or y.is_relative_to(x):
            raise ValueError("Separate the source, raw, private and supplement paths")
    if out.exists():
        raise FileExistsError("Choose a new private directory")
    with ZipFile(supplement) as z:
        if sorted(z.namelist()) != sorted(PINS) or any(i.file_size > 1_000_000 for i in z.infolist()):
            raise ValueError("Supplement inventory")
        payload = {name:z.read(name) for name in PINS}
    for name, data in payload.items():
        if hashlib.sha256(data).hexdigest() != PINS[name]:
            raise ValueError("Supplement digest " + name)
    subprocess.run([sys.executable,"-I","-B","-S",str(root/"reproduce.py"),"quick"],check=True)
    driver = out/"driver"
    out.mkdir(mode=0o700)
    driver.mkdir()
    for p in (root/"rebuild").glob("*.py"):
        (driver/p.name).write_bytes(p.read_bytes())
    for name,data in payload.items():
        (driver/name).write_bytes(data)
    subprocess.run([sys.executable,"-B",str(driver/"run.py"),"--raw",str(raw),
                    "--out",str(out/"job"),"--prepare-only"],check=True)
    print("PASS main study preparation. Keep this entire workspace private.")
if __name__ == "__main__":
    main()
