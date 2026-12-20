"""Check or acquire exactly the seven raw inputs. Network access is opt-in."""
import argparse, shutil, tempfile, urllib.request, zipfile
from pathlib import Path
from shared import HERE, PINS, check, verify

MU_ARCHIVE = "https://drive.google.com/uc?export=download&id=1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h"

def download(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent":"rank-specific-ann-rebuild/1"})
    with urllib.request.urlopen(req, timeout=90) as src, dest.open("xb") as dst:
        check(src.geturl().startswith("https://"), "HTTPS required")
        shutil.copyfileobj(src,dst,1<<20)


def download_mu(dest):
    """Follow only the named public dataset's large-file confirmation. Never execute ZIP contents."""
    from html.parser import HTMLParser
    from urllib.parse import urlencode
    class PublicForm(HTMLParser):
        action = ""
        inside = False
        def __init__(self):
            super().__init__()
            self.params = {}
        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == "form":
                self.inside = attrs.get("action") == "https://drive.usercontent.google.com/download"
                if self.inside:
                    self.action = attrs["action"]
            if tag == "input" and self.inside and attrs.get("name") in ("id","export","confirm","uuid"):
                self.params[attrs["name"]] = attrs["value"]
        def handle_endtag(self, tag):
            if tag == "form":
                self.inside = False
    first = dest.with_suffix(".response")
    download(MU_ARCHIVE,first)
    if zipfile.is_zipfile(first):
        first.replace(dest)
        return
    check(first.stat().st_size < 1000000, "Unexpected Drive response")
    html = first.read_text(encoding="utf8")
    form = PublicForm()
    form.feed(html)
    check("musique_data_v1.0.zip" in html and form.action and
          form.params.get("id") == "1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h" and
          form.params.get("export") == "download", "Use --musique with the official archive")
    download(form.action+"?"+urlencode(form.params),dest)

def extract_mu(src, dest):
    if not zipfile.is_zipfile(src):
        if src.suffix.lower() != ".jsonl":
            raise ValueError("Supply the official MuSiQue ZIP or answerable dev JSONL via --musique")
        shutil.copyfile(src,dest)
        return
    with zipfile.ZipFile(src) as z:
        entry, = [x for x in z.infolist() if x.filename.split("/")[-1]=="musique_ans_v1.0_dev.jsonl"]
        check(entry.file_size == 30439728, "Unexpected MuSiQue member")
        with z.open(entry) as f, dest.open("xb") as dst:
            shutil.copyfileobj(f,dst)

def acquire(raw, name, fetch=False, musique=None):
    pin = PINS["sources"][name]
    dest = raw / name
    check(not dest.resolve().is_relative_to(HERE), "Keep inputs outside the source tree")
    if dest.exists():
        return verify(dest,pin["sha256"])
    if not fetch and not (name=="musique.jsonl" and musique):
        raise FileNotFoundError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        temp = Path(tmp) / "input"
        if name == "musique.jsonl":
            if not musique:
                musique = Path(tmp) / "musique.zip"
                download_mu(musique)
            extract_mu(musique,temp)
        else:
            download(pin["url"],temp)
        sig = verify(temp,pin["sha256"])
        check(not dest.exists(),dest)
        temp.replace(dest)
        return sig

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("raw",type=Path)
    ap.add_argument("--fetch",action="store_true")
    ap.add_argument("--musique",type=Path)
    ap.add_argument("--only",choices=list(PINS["sources"]))
    a = ap.parse_args()
    for name in ([a.only] if a.only else PINS["sources"]):
        print(name,acquire(a.raw.resolve(),name,a.fetch,a.musique),flush=True)
