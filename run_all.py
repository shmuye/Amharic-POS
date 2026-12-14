"""One command that rebuilds every result from the raw corpus.

    python3 run_all.py              everything (GPAC steps are skipped if data/raw/GPAC.txt is missing)
    python3 run_all.py --skip-gpac  WIC only

Order: preprocess -> tune and train (alpha and k on validation) -> Viterbi checks and worked example ->
evaluation on the WIC test set (once) -> optional extension -> GPAC sampling and tagging ->
manual-sample scoring (only when both annotator files are filled in) -> error analysis.

All random choices use fixed seeds (42 for the split and GPAC sampling), so every run gives the same numbers.
Tested with Python 3.13 and the versions in requirements.txt.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
GPAC = ROOT / "data" / "raw" / "GPAC.txt"

STEPS = [
    ("1  preprocess WIC, split by article", "preprocess.py", True),
    ("2  tune alpha and k on validation, train final model", "tune.py", True),
    ("3  Viterbi against brute force", "test_viterbi.py", True),
    ("4  pipeline checks", "test_pipeline.py", True),
    ("5  worked example and underflow demo", "worked_example.py", True),
    ("6  evaluate on the WIC test set (used once)", "evaluate.py", True),
    ("7  extension: unknown-word classes", "extension.py", True),
    ("8  GPAC: sample and tag sentences", "gpac_apply.py", "gpac"),
    ("9  GPAC: score the manual sample", "gpac_eval.py", "manual"),
    ("10 error analysis (uses the GPAC results when they exist)", "error_analysis.py", True),
]


def run(script):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, str(SRC / script)], cwd=ROOT, env=env).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-gpac", action="store_true", help="do not run the GPAC steps")
    args = parser.parse_args()

    start = time.time()
    for title, script, kind in STEPS:
        print(f"\n===== {title} ({script}) =====", flush=True)
        if kind in ("gpac", "manual") and (args.skip_gpac or not GPAC.exists()):
            print("skipped: GPAC.txt not found (put it in data/raw/) or --skip-gpac given")
            continue
        code = run(script)
        if code and kind == "manual":
            print("note: the manual sample is not complete yet (see the message above); "
                  "fill outputs/gpac/manual/annotator_A.tsv and annotator_B.tsv, then run this step again")
        elif code:
            sys.exit(f"step failed: {script} (exit code {code})")
    print(f"\nAll steps finished in {time.time() - start:.0f} s. Results are in outputs/ and report/.")


if __name__ == "__main__":
    main()
