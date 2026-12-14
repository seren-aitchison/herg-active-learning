"""Reproduce the whole study: run the experiment, then draw the figures.

    python scripts/run_all.py

Honours AL_N_SEEDS / AL_MAX_LABELS (see 01_run_active_learning.py) so a quick
pass is `AL_N_SEEDS=3 AL_MAX_LABELS=800 python scripts/run_all.py`.
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for step in ("01_run_active_learning.py", "02_plot.py"):
    print(f"\n=== {step} ===", flush=True)
    sys.argv = [step]
    runpy.run_path(str(HERE / step), run_name="__main__")
