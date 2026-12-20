"""One local command. Computation never imports an archive, reader kit or legacy vector file."""
import argparse, os, subprocess, sys
from pathlib import Path
from shared import HERE, PINS, check, read, verify

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True,help="Seven pinned raw files")
    p.add_argument("--out",type=Path,required=True,help="A new dedicated working directory")
    p.add_argument("--cuda-python",type=Path,help="Python with the pinned GPU stack")
    p.add_argument("--report-dir",type=Path,help="Separate comparison directory to preserve earlier reports")
    p.add_argument("--fetch",action="store_true",help="Obtain missing inputs over HTTPS")
    p.add_argument("--musique",type=Path,help="Official ZIP or answerable dev JSONL")
    p.add_argument("--resume",action="store_true",help="Use previously verified outputs in this job only")
    p.add_argument("--prepare-only",action="store_true",help="Stop before CUDA encoding")
    p.add_argument("--seeds",nargs="+",type=int,choices=[11,23,37],default=[11])
    p.add_argument("--arms",nargs="+",choices=list("PCDE"),default=list("PCDE"))
    a = p.parse_args()
    raw, out = a.raw.resolve(), a.out.resolve()
    check(len(set(a.arms)) == len(a.arms) and len(set(a.seeds)) == len(a.seeds), "duplicate options")
    for x,y in ((out,HERE),(out,raw),(raw,HERE)):
        check(not x.is_relative_to(y) and not y.is_relative_to(x), "Use separate source, input and output paths")
    if a.report_dir:
        target = a.report_dir.resolve()
        check(not target.is_relative_to(HERE) and not target.is_relative_to(raw), "Unsafe report path")
    needs_cuda = not a.resume or any(not (out/n).is_file() for n in ("weights.npz","fp32_q.npy","fp32.npy"))
    if not a.prepare_only and needs_cuda:
        check(a.cuda_python and a.cuda_python.is_file(), "Supply --cuda-python")
    out.mkdir(parents=True,exist_ok=True)
    check(a.resume or not any(out.iterdir()), "Choose a clean directory or --resume")
    env = dict(os.environ, TMP=str(out), TEMP=str(out), TMPDIR=str(out), PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="12", OMP_DYNAMIC="FALSE",
               RAYON_NUM_THREADS="6", NVIDIA_TF32_OVERRIDE="0", CUBLAS_WORKSPACE_CONFIG=":4096:8",
               CUDA_CACHE_PATH=str(out/"cuda_cache"), TORCH_HOME=str(out/"torch"))
    def step(file, *args, gpu=False):
        local = env.copy()
        if file == "exact.py" or (file == "evaluate.py" and args[-1] == "P"):
            local["OPENBLAS_NUM_THREADS"] = "6"
        interpreter = sys.executable
        if gpu:
            interpreter = str(a.cuda_python.resolve())
            local.pop("PYTHONPATH",None)
            local["PYTHONNOUSERSITE"] = "1"
        print("Stage",file,flush=True)
        subprocess.run([interpreter,"-u","-B",str(HERE/file),*map(str,args)],env=local,cwd=out,check=True)
    args = ["--fetch"] if a.fetch else []
    if a.musique:
        args.extend(["--musique",a.musique.resolve()])
    step("fetch.py",raw,*args)
    for script,mark in [("corpus","corpus"),("selection","selection"),("queries","queries"),("graph","graph")]:
        if not (out/(mark+".json")).is_file():
            step(script+".py",raw,out)
    step("verify.py",out,"--prepare-only")
    if a.prepare_only:
        return
    if not (out/"weights.npz").exists():
        step("weights.py",raw,out,gpu=True)
    verify(out/"weights.npz",PINS["weight"])
    if not (out/"fp32_q.npy").exists():
        step("encode.py",out,"queries",gpu=True)
    verify(out/"fp32_q.npy",PINS["queries"])
    if not (out/"fp32.npy").exists():
        step("encode.py",out,"documents",gpu=True)
    verify(out/"fp32.npy",PINS["db"])
    if not (out/"exact.json").exists():
        step("exact.py",out)
    for seed in a.seeds:
        for arm in a.arms:
            if not (out/f"{seed}_{arm}_eval.json").exists():
                step("evaluate.py",out,seed,arm)
    opts = ["--report-dir",a.report_dir.resolve()] if a.report_dir else []
    step("verify.py",out,"--seeds",*a.seeds,"--arms",*a.arms,*opts)

if __name__ == "__main__":
    main()
