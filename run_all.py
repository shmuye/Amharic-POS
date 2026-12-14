"""One command that rebuilds every result from the raw corpus.

    python3 run_all.py              everything (GPAC sampling is skipped if data/raw/GPAC.txt is missing)
    python3 run_all.py --skip-gpac  WIC only

Order: preprocess -> tune and train (alpha and k on validation) -> Viterbi checks and worked example ->
validation-only diagnostics -> evaluation on the WIC test set (once) -> optional extension ->
GPAC sampling and tagging -> manual-sample scoring -> error analysis.

The manual sample is scored with both annotators when annotator_B.tsv is complete, otherwise with
annotator A alone (gpac_eval.py --single).

All random choices use fixed seeds (42 for the split and GPAC sampling), so every run gives the same numbers.
The whole run is also written to outputs/run_log.txt. Tested with Python 3.13 and the versions in
requirements.txt.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
WIC = ROOT / "data" / "raw" / "wic.vert.gz"
GPAC = ROOT / "data" / "raw" / "GPAC.txt"
MANUAL_DIR = ROOT / "outputs" / "gpac" / "manual"
LOG = ROOT / "outputs" / "run_log.txt"

# (title, script, kind): "required" stops the run on failure, "gpac" needs GPAC.txt,
# "manual" scores the hand-tagged sample and only warns on failure.
STEPS = [
    ("1  preprocess WIC, split by article", "preprocess.py", "required"),
    ("2  tune alpha and k on validation, train final model", "tune.py", "required"),
    ("3  Viterbi against brute force", "test_viterbi.py", "required"),
    ("4  pipeline checks", "test_pipeline.py", "required"),
    ("5  worked example and underflow demo", "worked_example.py", "required"),
    ("6  validation check: spelling fold", "fold_check.py", "required"),
    ("7  validation check: HMM vs baseline on known words", "diagnose_val.py", "required"),
    ("8  evaluate on the WIC test set (used once)", "evaluate.py", "required"),
    ("9  extension: unknown-word classes", "extension.py", "required"),
    ("10 GPAC: sample and tag sentences", "gpac_apply.py", "gpac"),
    ("11 GPAC: score the manual sample", "gpac_eval.py", "manual"),
    ("12 error analysis (uses the GPAC results when they exist)", "error_analysis.py", "required"),
]


def annotator_complete(path):
    """True when every row of an annotator file has a tag."""
    if not path.exists():
        return False
    with open(path, encoding="utf-8") as f:
        rows = [line.rstrip("\n").split("\t") for line in f][1:]
    return bool(rows) and all(len(r) > 2 and r[2].strip() for r in rows if any(r))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-gpac", action="store_true", help="do not run the GPAC steps")
    args = parser.parse_args()

    if not WIC.exists():
        sys.exit(f"Missing {WIC}. Put wic.vert.gz in data/raw/ first.")
    # Consoles that cannot show Ge'ez script (e.g. Windows cp1252) print "?"; the log keeps full UTF-8.
    sys.stdout.reconfigure(errors="replace")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    start = time.time()
    warnings = []

    with open(LOG, "w", encoding="utf-8") as log:
        def say(text=""):
            print(text, flush=True)
            log.write(text + "\n")

        for title, script, kind in STEPS:
            command = [script]
            if kind == "manual" and not annotator_complete(MANUAL_DIR / "annotator_B.tsv"):
                command.append("--single")
            say(f"\n===== {title} ({' '.join(command)}) =====")
            if kind in ("gpac", "manual") and args.skip_gpac:
                say("skipped: --skip-gpac given")
                continue
            if kind == "gpac" and not GPAC.exists():
                say(f"skipped: {GPAC.relative_to(ROOT)} not found")
                warnings.append(title)
                continue

            step_start = time.time()
            process = subprocess.Popen(
                [sys.executable, str(SRC / command[0]), *command[1:]], cwd=ROOT, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
            for line in process.stdout:
                say(line.rstrip("\n"))
            code = process.wait()
            say(f"(took {time.time() - step_start:.0f} s)")

            if code and kind == "manual":
                say("note: the manual sample is not complete yet (see the message above): finish the "
                    "annotator files in outputs/gpac/manual/ or the final_tag column of disagreements.tsv, "
                    "then run this step again")
                warnings.append(title)
            elif code:
                say(f"step failed: {script} (exit code {code})")
                sys.exit(code)

        say(f"\nAll steps finished in {time.time() - start:.0f} s. Results are in outputs/ and report/.")
        if warnings:
            say("Skipped or with warnings: " + "; ".join(warnings))
        say(f"Log saved to {LOG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
