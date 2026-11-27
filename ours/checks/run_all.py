"""Run the checks with one command. Works on Windows, macOS and Linux.

    uv run python ours/checks/run_all.py                 # submitted file: audit, repair, audit again, viewer (under a minute)
    uv run python ours/checks/run_all.py --full          # also seeds 0-2: generate, repair, score, second utility test (about 15 minutes)
    uv run python ours/checks/run_all.py --full --sdv    # also the SDV baselines (about 40 minutes more)

Files that already exist in results/checks/ are not generated again.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OURS, CHECKS, OUT = ROOT / "ours", ROOT / "ours/checks", ROOT / "results/checks"
SUBMITTED = OURS / "submissions/v3_seed10.parquet"


def env():
    """On macOS without libomp, let XGBoost use scikit-learn's copy of OpenMP."""
    e = dict(os.environ)
    if sys.platform == "darwin":
        import sklearn
        lib = Path(sklearn.__file__).parent / ".dylibs"
        if lib.exists():
            e["DYLD_FALLBACK_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(lib), e.get("DYLD_FALLBACK_LIBRARY_PATH")]))
    e["PYTHONWARNINGS"] = "ignore"
    return e


def run(title, script, *args):
    print(f"\n=== {title} ===", flush=True)
    t0 = time.time()
    subprocess.run([sys.executable, str(script), *map(str, args)], cwd=ROOT, env=env(), check=True)
    print(f"({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="also generate, repair and score seeds")
    ap.add_argument("--sdv", action="store_true", help="also run the SDV baselines (slow)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    fixed = OUT / "v3fix_seed10.parquet"
    run("Repair the submitted file", CHECKS / "extra_repair.py", SUBMITTED, fixed)
    run("Rule audit: submitted file, before and after the repair", CHECKS / "rule_audit.py", SUBMITTED, fixed)
    run("Browser page with all patients", CHECKS / "make_viewer.py")

    if a.full:
        raw = [OUT / f"v3_seed{s}.parquet" for s in a.seeds]
        fix = [OUT / f"v3fix_seed{s}.parquet" for s in a.seeds]
        for s, r, f in zip(a.seeds, raw, fix):
            if not r.exists():
                run(f"Generate v3, seed {s}", OURS / "synth.py", "--seed", s, "--out", r)
            run(f"Repair seed {s}", CHECKS / "extra_repair.py", r, f, "--seed", s)
        run("Rule audit: seeds, before and after the repair", CHECKS / "rule_audit.py", *raw, *fix)
        run("Official score: seeds before the repair", OURS / "score.py", *raw)
        run("Official score: seeds after the repair", OURS / "score.py", *fix)
        run("Second utility test: other models, trained on synthetic vs real", CHECKS / "second_utility.py", *raw)

    if a.sdv:
        for m in ["gc", "tvae", "ctgan"]:
            files = [OUT / f"sdv_{m}_seed{s}.parquet" for s in a.seeds]
            todo = [s for s, f in zip(a.seeds, files) if not f.exists()]
            if todo:
                run(f"SDV {m}: fit and sample", CHECKS / "sdv_baselines.py", "--model", m, "--seeds", *todo)
            run(f"SDV {m}: rule audit", CHECKS / "rule_audit.py", *files)
            run(f"SDV {m}: official score", OURS / "score.py", *files)

    print(f"\nDone. Open {OUT / 'data_viewer.html'} in a browser to see the patients.")


if __name__ == "__main__":
    main()
