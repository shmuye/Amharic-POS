#!/bin/sh
# Same as: python3 run_all.py   (pass --skip-gpac to leave out the GPAC steps)
cd "$(dirname "$0")" && python3 run_all.py "$@"
