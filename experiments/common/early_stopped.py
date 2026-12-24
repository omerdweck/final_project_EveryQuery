"""Exit 0 if a run's metrics.csv shows that EarlyStopping (not a crash) ended training: the last `patience`
validations did not improve tuning/loss by min_delta.  Defaults = conditional_multitask_ar_config.yaml.
  early_stopped.py <metrics.csv>"""
import csv
import sys

PATIENCE, MIN_DELTA = 20, 5e-5


def early_stopped(losses, patience=PATIENCE, min_delta=MIN_DELTA):
    best, wait = float("inf"), 0
    for x in losses:
        best, wait = (x, 0) if x < best - min_delta else (best, wait + 1)
    return wait >= patience


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        rows = [float(r["tuning/loss"]) for r in csv.DictReader(f) if r.get("tuning/loss")]
    sys.exit(0 if early_stopped(rows[1:]) else 1)  # rows[0] = the validation before training
