"""Artifact commands. Network downloads require an explicit fetch option."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
REPLAY = "evidence-replay.zip"
PARTS = ("scnet8-11.zip", "scnet8-23.zip", "scnet8-37.zip", "scnet8-v1.zip", "scnet8-v2.zip")


def need(test, message):
    if not test:
        raise ValueError(message)


def manifest(name):
    rows = [line.split("  ", 1) for line in (ROOT / name).read_text("ascii").splitlines()]
    pairs = {file: pin for pin, file in rows}
    need(len(rows) == len(pairs) and len(pairs), "Invalid digest inventory")
    return pairs


def check(path, pin):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as f:
        need(hashlib.file_digest(f, "sha256").hexdigest() == pin, f"SHA-256 mismatch for {path.name}")


def rows(name):
    with (ROOT / "checks" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def quick():
    for file, pin in manifest("SOURCE.sha256").items():
        check(ROOT / file, pin)

    def high(name):
        return [r for r in rows(name) if (r["arm"], r["basis"], r["pool"]) == ("E", "high", "holdout")]

    pairs = high("pairs")
    need([int(p["seed"]) for p in pairs] == [11, 23, 37], "Unexpected paired builds")
    need(all((p["H"], p["P"], p["n"]) == ("H256", "P128x400", "2000") for p in pairs), "Comparison")
    gaps = [int(p["H_full"]) - int(p["P_full"]) for p in pairs]
    after = [int(p["H_fix"]) - int(p["P_fix"]) for p in pairs]
    hit = [sum(int(r["net"]) for r in high("positions") if int(r["rank"]) == k) for k in range(1, 6)]
    need(gaps == [-26, -26, -32] and after == [-7, -7, -11], "Coverage contrast")
    need(hit == [-92, 9, 60, 39, 63], "Rank contrast")
    print("Paired coverage gaps H - P", gaps, "after first-neighbor repair", after)
    print(f"Reduction in net deficit {100*(1-sum(after)/sum(gaps)):.1f}%")
    print("Hits by rank", hit, "total", sum(hit))

    def grid(name, w):
        return {r["setting"]: r for r in rows("scnet8/summary/" + name)
                if r["seed"] == "11" and int(r["workers"]) == w and r["mode"] == "serial"
                and r["family"] in {"PQ", "HNSW"}}

    def p95(r):
        return float(r["p95_ms"])

    rules = dict(Recall5="r5_pct", Recall1="r1_pct", I5="i5", FirstInFive="first_in_five_pct", Coverage="full")
    data = [r for r in rows("boundaries/performance") if r["axis"] == "p95_ms"]
    changed = []
    count = 0
    for w in (1, 2, 4, 8):
        cal, test = grid("calibration", w), grid("operating_points", w)
        need(len(cal) == 27 and set(cal) == set(test), "Incomplete grid")

        def choose(t, rule):
            eligible = [k for k in cal if p95(cal[k]) <= t]
            return min(eligible, key=lambda k: (-float(cal[k][rules[rule]]), p95(cal[k]), k))

        for t in sorted({p95(r) for r in cal.values()}):
            cell = {r["rule"]: r for r in data if int(r["workers"]) == w and r["tag"] == "break"
                    and float(r["limit"]) == t}
            need(set(cell) == set(rules), "Missing selection rule")
            ref = choose(t, "Recall5")
            for rule, r in cell.items():
                selected = choose(t, rule)
                gain = int(test[selected]["full"]) - int(test[ref]["full"])
                need(selected == r["choice"] and int(r["gain"]) == gain, "Choice or gain disagreement")
                need((p95(test[selected]) <= t) == bool(int(r["met"])), "Budget disagreement")
                if rule == "I5" and ref != selected:
                    need(gain > 0, "Changed I5 contrast")
                    changed.append((ref, selected))
                count += 1
        for workers, tag, expected in ((8, "4ms", 144), (8, "MergeP95", 50), (4, "MergeP95", -39)):
            if workers != w:
                continue
            t = float(next(r["limit"] for r in data if r["workers"] == str(w) and r["tag"] == tag))
            a, b = choose(t, "Recall5"), choose(t, "Recall1")
            gain = int(test[b]["full"]) - int(test[a]["full"])
            need(max(p95(test[a]), p95(test[b])) <= t and gain == expected, "Budget case")
            print(f"{w} workers at {t:.3f} ms, {a} to {b}, coverage change {gain:+d} of 2000")
    need((count, len(changed), len(set(changed))) == (540, 15, 6), "Decision count")
    print("I5 changes 15 of 108 thresholds across 6 distinct pairs")
    f = {r["complete"]: r for r in rows("transfer/reader") if r["metric"] == "F1"}
    better = int(f["H"]["H_better"]) + int(f["P"]["P_better"])
    worse = int(f["H"]["P_better"]) + int(f["P"]["H_better"])
    tied = int(f["all"]["same"])
    need((better, worse, tied) == (26, 1, 31), "Conditional reader scores")
    print("Full evidence side wins, loses, ties on 58 disagreements", better, worse, tied)
    p = rows("placement/placement-193304/pairs")
    for rep in range(4):
        b = {r["setting"]: r for r in p if r["path"] == "full" and r["metric"] == "p95_ms" and int(r["rep"]) == rep}
        gaps = [float(b["E256"][k]) - float(b["P48x200"][k]) for k in ("compact", "split")]
        need(gaps[0] > 0 > gaps[1], f"Placement reversal in round {rep}")
    print("PASS aggregate audit, 540 choices, 4 paired placement rounds")


def replay_mirror():
    # The replay archive predates the rebuild tools. Verify the archive's own versions.
    return json.loads((ROOT / "rebuild/archive_mirror.json").read_bytes())


def run(action, folder, scratch):
    pins = manifest("ARTIFACTS.sha256")
    need(set(pins) == {REPLAY, *PARTS, "scnet8-check.tar.gz"}, "Release inventory")
    if action == "verify":
        for name, pin in pins.items():
            check(folder / name, pin)
            print("Verified", name, flush=True)
        return
    if action == "inputs":
        subprocess.run([sys.executable, "-B", str(ROOT / "tools/service_inputs.py"), str(folder)], check=True)
        return
    archive = folder / REPLAY
    check(archive, pins[REPLAY])
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OMP_NUM_THREADS="2")
    with tempfile.TemporaryDirectory(dir=scratch, prefix="ann-replay-") as tmp:
        base = Path(tmp).resolve()
        with zipfile.ZipFile(archive) as z:
            for entry in z.infolist():
                need((base / entry.filename).resolve().is_relative_to(base), "Archive path")
            z.extractall(base)
        for entry in (base / "SHA256SUMS").read_text("utf8").splitlines():
            pin, name = entry.split("  ", 1)
            need((base / name).resolve().is_relative_to(base), "Manifest path")
            check(base / name, pin)
        for name, pin in replay_mirror().items():
            check(base / name, pin)
        cmds = [["service_traces.py"]] if action == "traces" else [
            ["check.py"], ["replay.py", "--replay"], ["test_import.py"]]
        for cmd, *args in cmds:
            subprocess.run([sys.executable, "-B", "tools/" + cmd, *args], cwd=base, check=True, env=env)
        print("PASS", action, "from verified archive")


COMMANDS = {"rebuild": "run.py", "check-rebuild": "verify.py", "transfer": "transfer.py",
            "wiki-legacy": "wiki_legacy.py", "readers": "readers.py", "history": "history.py",
            "scnet": "scnet.py"}


def rebuild(action, argv):
    # Verify the exact source inventory before running code from the new directory.
    pins = manifest("SOURCE.sha256")
    scripts = {r for r in pins if r.startswith("rebuild/")}
    need(scripts == {f.relative_to(ROOT).as_posix() for f in (ROOT / "rebuild").rglob("*")
                     if f.is_file() and f.suffix in {".py", ".json", ".md", ".txt"}}, "Rebuild inventory")
    entry = COMMANDS[action]
    need("rebuild/" + entry in scripts, "Missing rebuild entry")
    for path in sorted(pins):
        check(ROOT / path, pins[path])
    subprocess.run([sys.executable, "-B", "-u", str(ROOT / "rebuild" / entry), *argv], check=True)


def main():
    if not __debug__ or sys.version_info < (3, 11):
        raise SystemExit("Use Python 3.11 or newer with assertions enabled")
    if sys.argv[1:2] == ["check-paper"]:
        for path, pin in manifest("SOURCE.sha256").items():
            check(ROOT / path, pin)
        return subprocess.run([sys.executable, "-B", str(ROOT / "tools/rebuilt_tables.py"),
                               *sys.argv[2:]], check=True)
    if len(sys.argv) > 1 and sys.argv[1] in COMMANDS:
        return rebuild(sys.argv[1], sys.argv[2:])
    p = argparse.ArgumentParser(description=__doc__, epilog=(
        "For an independent build use reproduce.py rebuild --help. "
        "Other commands include transfer, wiki-legacy, readers, history, scnet, check-rebuild and check-paper. Use COMMAND --help."))
    p.add_argument("action", choices=("quick", "verify", "inputs", "traces", "full"), nargs="?", default="quick")
    p.add_argument("--files", type=Path, default=ROOT / "downloads")
    p.add_argument("--scratch", type=Path, default=ROOT)
    args = p.parse_args()
    quick()
    if args.action != "quick":
        run(args.action, args.files.resolve(), args.scratch.resolve())


if __name__ == "__main__":
    main()
