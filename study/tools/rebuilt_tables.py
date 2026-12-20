"""Recompute the FP32 or five-arm comparison of pairs.csv and positions.csv from new search traces."""
import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rebuild"))
from shared import PINS, check, put, read, sha, verify
from indexes import digest
from evaluate import EF, LOW, PQ, POOLS

BANDS = {"low": (900, 930), "mid": (940, 960), "high": (965, 985)}
ANCHORS = {"D": {"anchor93": (128, 48, 100)},
           "E": {"anchor96": (128, 64, 200), "anchor98": (256, 128, 400)}}
DENOM = 358 * 5


def names(triple):
    ef, probes, k = triple
    return f"H{ef}", f"P{probes}x{k}"


def choose(counts, menu, band):
    """Use integer calibration hit counts only. An empty band stays empty."""
    lo, hi = band
    eligible = []
    for ef, (n, k) in itertools.product(menu, PQ):
        left, right = (counts[key] for key in names((ef, n, k)))
        gap = abs(left - right)
        if (1000 * min(left, right) >= lo * DENOM and 1000 * max(left, right) <= hi * DENOM
                and gap * 100 <= DENOM):
            offset = abs(1000 * (left + right) - (lo + hi) * DENOM)
            eligible.append((gap, offset, ef, n, k))
    return min(eligible)[2:] if eligible else None


def settings(cal, arm):
    menu = LOW + EF if arm == "E" else EF
    choices = {"fixed": (256, 24, 100), "original90": choose(cal, EF, BANDS["low"])}
    choices.update({name: choose(cal, menu, band) for name, band in BANDS.items()})
    choices.update(ANCHORS.get(arm, {}))
    return choices


def count(mask):
    return int(np.count_nonzero(mask))


def percent(a, b):
    return round(100 * a / b, 6)


def read_arm(out, seed, arm, exact, gold, annotated, historical=False):
    tag = f"{seed}_{arm}"
    path = out / f"{tag}_eval.npz"
    if historical:
        pin = read(ROOT / "rebuild/history_pins.json")[tag]
        meta = read(out / f"{tag}.json")
        check(meta["index"] == pin["sha"] and meta["fields"] == pin["fields"], tag)
        fields = sorted({k.split("_")[0] for k in pin["fields"]})
        with np.load(path, allow_pickle=False) as z:
            check({k: digest(z[k]) for k in z.files} == pin["fields"], tag)
    else:
        meta = read(out / f"{tag}_eval.json")
        check(meta["index"] == read(out / f"{tag}.json")["sha"], tag)
        fields = meta["fields"]
    verify(path, meta["trace"])
    result = {}
    with np.load(path, allow_pickle=False) as archive:
        for name in fields:
            ids = archive[name + "_ids"]
            paths = archive[name + "_paths"]
            check(ids.shape == (3558, 5) and paths.shape == (2, 3558, 15), name)
            hits = (ids[:, :, None] == exact[:, None, :]).any(axis=1)
            first = hits[:, 0] & annotated[:, 0]
            coverage = []
            for matrix in paths:
                present = (matrix[:, :, None] == gold[:, None, :]).any(axis=1)
                coverage.append((present | (gold < 0)).all(axis=1))
            result[name] = hits, first, *coverage
    return result


def rows(seed, arm, by_name, masks, annotated):
    cal = {key: count(v[0][masks["cal"]]) for key, v in by_name.items()}
    for basis, triple in settings(cal, arm).items():
        if triple is None:
            continue
        H, P = names(triple)
        band = BANDS["low"] if basis == "original90" else BANDS.get(basis)
        hu, hg, hy, hf = by_name[H]
        pu, pg, py, pf = by_name[P]
        for pool, mask in masks.items():
            n = count(mask)
            tag = dict(seed=seed, arm=arm, basis=basis, H=H, P=P, pool=pool)
            h, p = count(hu[mask]), count(pu[mask])
            inside = "NA" if band is None else int(
                min(h, p)*1000 >= band[0]*n*5 and max(h, p)*1000 <= band[1]*n*5)
            row = dict(**tag, n=n, H_cal=percent(cal[H], DENOM), P_cal=percent(cal[P], DENOM),
                       cal_gap=percent(cal[H]-cal[P], DENOM), H_R5=percent(h, 5*n), P_R5=percent(p, 5*n),
                       R5_gap=percent(h-p, 5*n), gap_gt_1=int(abs(h-p)*100 > 5*n), in_band=inside,
                       eligible1=count(mask & annotated[:, 0]))
            for label, left, right, prefix in (("first", hg, pg, "first_"),
                                                ("full", hy, py, ""), ("fix", hf, pf, "fix_")):
                row["H_"+label] = count(mask & left)
                row["P_"+label] = count(mask & right)
                row[label+"_gap"] = row["H_"+label] - row["P_"+label]
                row[prefix+"Honly" if prefix else "H_only"] = count(mask & left & ~right)
                row[prefix+"Ponly" if prefix else "P_only"] = count(mask & right & ~left)
            row["full_pp"] = percent(row["full_gap"], n)
            yield "pairs", row
            total = 0
            for i in range(5):
                a = mask & hu[:, i] & ~pu[:, i]
                b = mask & pu[:, i] & ~hu[:, i]
                relevant = annotated[:, i]
                net = count(a)-count(b)
                labeled = count(a & relevant)-count(b & relevant)
                total += net
                yield "positions", dict(**tag, rank=i+1, n=n, annotated=count(mask & relevant),
                                        H_only=count(a), P_only=count(b), net=net,
                                        annotated_net=labeled, unannotated_net=net-labeled)
            check(total == h-p, "rank counts do not sum to the Recall@5 numerator")


def compute(out, seeds, history=None, mixed=False):
    for name in ("gold.npy", "rows.json"):
        verify(out / name, PINS["inputs"][name])
    reference = history / "mixed_exact.npz" if mixed else out / "fp32_exact.npz"
    with np.load(reference, allow_pickle=False) as data:
        ids, scores = data["ids"], data["scores"]
    pins = read(ROOT / "rebuild/history_pins.json")["exact"] if mixed else [PINS["exact_ids"], PINS["exact_scores"]]
    check([digest(ids), digest(scores)] == pins, "exact reference")
    exact = ids[:, :5]
    gold = np.load(out / "gold.npy", allow_pickle=False)
    annotated = (gold[:, :, None] == exact[:, None, :]).any(axis=1)
    domain = np.array([row[0] for row in read(out / "rows.json")])
    ix = np.arange(len(ids))
    masks = {k: (ix >= v.start) & (ix < v.stop) for k, v in POOLS.items()}
    for name in ("hotpot", "musique"):
        masks["original_"+name] = masks["original"] & (domain == name)
    strict = (-np.diff(scores[:, :6], axis=1) > 1e-12).all(axis=1)
    masks.update({k+"_strict": m & strict for k, m in masks.items()})
    result = {"pairs": [], "positions": []}
    for seed in seeds:
        pq = read_arm(history if mixed else out, seed, "P", exact, gold, annotated, mixed)
        for arm in ("A" if mixed else "BCDE" if history else "CDE"):
            graph = read_arm(history if arm in "AB" else out, seed, arm, exact, gold, annotated, arm in "AB")
            for table, row in rows(seed, arm, {**graph, **pq}, masks, annotated):
                result[table].append(row)
    if history and not mixed:
        old = compute(out, seeds, history, True)
        for table in result:
            result[table].extend(old[table])
    return result


def compare(table, actual, seeds, dest, arms="CDE"):
    # Raw counts and the calibration choices above are finalized before opening the target table.
    with (ROOT / "checks" / (table+".csv")).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        expected = [r for r in reader if int(r["seed"]) in seeds and r["arm"] in arms]
        columns = reader.fieldnames
    target = dest / (table+".csv")
    with target.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(actual)
    keys = ["seed", "arm", "basis", "pool"] + (["rank"] if table == "positions" else [])
    def keyed(data):
        items = {tuple(str(r[k]) for k in keys): {n: str(r[n]) for n in columns} for r in data}
        check(len(items) == len(data), "duplicate row")
        return items
    current, old = keyed(actual), keyed(expected)
    mismatches = [k for k in sorted(current.keys() | old.keys()) if current.get(k) != old.get(k)]
    return dict(rows=len(actual), expected=len(expected), changed_rows=len(mismatches),
                first_changed=mismatches[:5], sha256=sha(target))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", choices=[11, 23, 37], default=[11, 23, 37])
    ap.add_argument("--report-dir", type=Path)
    ap.add_argument("--history", type=Path, help="Add the original-order arms and mixed PQ")
    args = ap.parse_args()
    arms = "ABCDE" if args.history else "CDE"
    check(len(set(args.seeds)) == len(args.seeds), "duplicate seeds")
    dest = (args.report_dir or args.out / ("paired_all" if args.history else "paired")).resolve()
    check(not dest.is_relative_to(ROOT), "Keep results outside the repository")
    result = compute(args.out, args.seeds, args.history)
    dest.mkdir(exist_ok=True, parents=True)
    report = {t: compare(t, v, args.seeds, dest, arms) for t, v in result.items()}
    high = [r for r in result["pairs"] if (r["arm"], r["basis"], r["pool"]) == ("E","high","holdout")]
    report["holdout"] = high
    put(dest / "audit.json", report)
    for k in ("pairs", "positions"):
        print(k, report[k]["rows"], "rows,", report[k]["changed_rows"], "changed")
    print("Coverage gaps", [r["full_gap"] for r in high], "after Restore-1", [r["fix_gap"] for r in high])
    check(not any(report[k]["changed_rows"] for k in ("pairs","positions")), "Table drift. See audit.json")
    print("PASS paired paper tables for", arms, args.seeds)


if __name__ == "__main__":
    main()
