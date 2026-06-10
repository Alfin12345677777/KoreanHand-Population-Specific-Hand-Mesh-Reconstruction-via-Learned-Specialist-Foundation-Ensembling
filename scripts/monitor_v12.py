#!/usr/bin/env python3
"""
Autonomous monitor for v12a/v12b training.
Reads logs, applies decision rules, and launches next experiment when ready.

Decision rules (applied at epoch >= 30, stable for 5+ epochs):
  Case 1: fh_b < 15.5               → IH rotation helps, recommend v12c
  Case 2: fh_a < 15.5, fh_b >= fh_a → IH images help, rotation neutral
  Case 3: fh_a > 16.0 AND fh_b > 16.0  → Data not enough → launch v13
  Case 4: fh_b > fh_a + 0.5         → IH rotation HURTS → disable it

Run via cron every 4 hours:
  0 */4 * * * /home/user/Documents/Handpose_project/my_venv/bin/python \
    /home/user/Documents/Handpose_project/scripts/monitor_v12.py \
    >> /home/user/Documents/Handpose_project/outputs/logs/monitor_cron.log 2>&1
"""

import re
import os
import sys
import subprocess
from pathlib import Path
from datetime import datetime
from statistics import stdev

PROJECT = Path("/home/user/Documents/Handpose_project")
LOG_A   = PROJECT / "outputs/logs/hybrid_v12a.log"
LOG_B   = PROJECT / "outputs/logs/hybrid_v12b.log"
STATUS  = PROJECT / "outputs/logs/monitor_status.txt"
DECISION= PROJECT / "outputs/logs/monitor_decision.txt"
TRAIN   = PROJECT / "scripts/train_hybrid_rgb_gcn.py"

V13_CMD = [
    "nohup",
    str(PROJECT / "my_venv/bin/python"),
    str(TRAIN),
    "--tag", "hybrid_v13",
    "--epochs", "200",
    "--batch-size", "128",
    "--cnn-backbone", "resnet50",
    "--use-augmented",
    "--img-proj-dim", "512",
    "--init-from", str(PROJECT / "models/semgcn_hybrid_v10b_best_rot.pth"),
    "--lambda-rot", "5.0",
    "--use-weighted-rot",
    "--lambda-fk", "1.0",
    "--lambda-bmc", "2.0",
    "--rot-targets", str(PROJECT / "data/rotation_targets_blended.npy"),
    "--img-dropout", "0.2",
    "--phase2-epoch", "1",
    "--phase3-epoch", "150",
    "--lr-fusion", "5e-4",
    "--lr-cnn", "2e-5",
    "--lr-gcn-p2", "0",
    "--lr-cnn-p2", "2e-5",
    "--lr-fusion-p2", "5e-4",
    "--ih-rot-weight", "0.25",
]


def parse_log(log_path, has_ih=False):
    """Return list of (epoch, fh_rot) tuples from log file."""
    if not log_path.exists():
        return []
    results = []
    # Pattern: "Epoch [   N/100]  ... (FH=17.2)" or "(FH=17.2/IH=20.5)"
    pat = re.compile(r'Epoch \[\s*(\d+)/\d+\].*\(FH=([\d.]+)(?:/IH=[\d.]+)?\)')
    for line in log_path.read_text(errors="ignore").splitlines():
        m = pat.search(line)
        if m:
            epoch = int(m.group(1))
            fh = float(m.group(2))
            results.append((epoch, fh))
    return results


def is_stable(values, window=5, threshold=0.3):
    """Return True if last `window` values have std < threshold."""
    if len(values) < window:
        return False
    recent = [v for _, v in values[-window:]]
    return stdev(recent) < threshold


def already_running(tag):
    try:
        out = subprocess.check_output(["ps", "aux"], text=True)
        return f"--tag {tag}" in out
    except Exception:
        return False


def flag_exists(flag_name):
    """Check if --flag-name is implemented in train script."""
    if not TRAIN.exists():
        return False
    return flag_name in TRAIN.read_text(errors="ignore")


def write_file(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "a") as f:
        f.write(f"\n[{ts}]\n{content}\n")
    print(content)


def main():
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n{'='*60}")
    print(f"Monitor run at {ts}")
    print(f"{'='*60}")

    data_a = parse_log(LOG_A, has_ih=False)
    data_b = parse_log(LOG_B, has_ih=True)

    if not data_a and not data_b:
        write_file(STATUS, "No log data found yet. Training may not have started.")
        return

    cur_a = data_a[-1] if data_a else (0, 99.0)
    cur_b = data_b[-1] if data_b else (0, 99.0)
    epoch_a, fh_a = cur_a
    epoch_b, fh_b = cur_b
    cur_epoch = min(epoch_a, epoch_b)

    status = (
        f"v12a: epoch {epoch_a}/100, FH_rot={fh_a:.2f}°\n"
        f"v12b: epoch {epoch_b}/100, FH_rot={fh_b:.2f}°"
    )
    print(status)
    write_file(STATUS, status)

    # Not ready yet
    if cur_epoch < 30:
        print(f"  → epoch {cur_epoch} < 30, waiting...")
        return

    stable_a = is_stable(data_a)
    stable_b = is_stable(data_b)

    if not stable_a or not stable_b:
        print(f"  → Metrics not stable yet (need std < 0.3° over last 5 epochs). Waiting...")
        return

    # Check if we already made a decision
    if DECISION.exists():
        existing = DECISION.read_text()
        if "DECISION MADE" in existing:
            print("  → Decision already recorded. Nothing to do.")
            return

    print(f"\n  *** DECISION POINT reached at epoch {cur_epoch} ***")
    print(f"  fh_a = {fh_a:.2f}°, fh_b = {fh_b:.2f}°")

    # --- Case 1: v12b is clearly winning ---
    if fh_b < 15.5:
        msg = (
            f"DECISION MADE — Case 1 (IH rotation HELPS)\n"
            f"v12b FH_rot={fh_b:.2f}° < 15.5° at epoch {cur_epoch}.\n"
            f"IH rotation supervision is beneficial at 0.25 weight.\n"
            f"Recommendation: launch v12c (--ih-rot-weight 1.0) when a GPU is free.\n"
            f"No auto-launch: need manual GPU selection."
        )
        write_file(DECISION, msg)
        return

    # --- Case 2: v12a is winning, v12b not much different ---
    if fh_a < 15.5 and fh_b >= fh_a - 0.3:
        msg = (
            f"DECISION MADE — Case 2 (IH images help, rotation neutral)\n"
            f"v12a FH_rot={fh_a:.2f}° at epoch {cur_epoch}, v12b FH_rot={fh_b:.2f}°.\n"
            f"IH images improve the CNN. IH rotation neither helps nor hurts significantly.\n"
            f"Recommendation: stick with 0.25 weight OR try architecture upgrade next."
        )
        write_file(DECISION, msg)
        return

    # --- Case 4: v12b worse than v12a by > 0.5° ---
    if fh_b > fh_a + 0.5:
        msg = (
            f"DECISION MADE — Case 4 (IH rotation HURTS)\n"
            f"v12b FH_rot={fh_b:.2f}° > v12a FH_rot={fh_a:.2f}° + 0.5° at epoch {cur_epoch}.\n"
            f"IH rotation supervision is adding noise (5 LOW-axis joints contaminating signal).\n"
            f"Recommendation: disable IH rotation loss, proceed with architecture upgrade (v13)."
        )
        write_file(DECISION, msg)
        return

    # --- Case 3: Both stuck above 16.0° → architecture upgrade ---
    if fh_a > 16.0 and fh_b > 16.0:
        msg_prefix = (
            f"DECISION MADE — Case 3 (data not enough, architecture upgrade)\n"
            f"v12a={fh_a:.2f}°, v12b={fh_b:.2f}°, both > 16.0° at epoch {cur_epoch}.\n"
            f"More data (286K IH) is insufficient to break the plateau.\n"
            f"Root cause: CNN path only 22% of rot_head input (128-dim vs 450-dim GCN).\n"
            f"Action: launching v13 (img_proj_dim 512 → CNN becomes 53% of input).\n"
        )

        # Check if already running
        if already_running("hybrid_v13"):
            write_file(DECISION, msg_prefix + "v13 already running — no duplicate launch.")
            return

        # Check if --img-proj-dim is implemented
        if not flag_exists("img_proj_dim") and not flag_exists("img-proj-dim"):
            write_file(
                DECISION,
                msg_prefix +
                "BLOCKED: --img-proj-dim flag not implemented in train_hybrid_rgb_gcn.py.\n"
                "Need to add it before launching v13."
            )
            return

        # Find a free GPU (not running v12a or v12b)
        # Default to GPU 0 if it appears free, else GPU 2 or 3
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "0"

        log_v13 = str(PROJECT / "outputs/logs/hybrid_v13.log")
        with open(log_v13, "a") as out_f:
            proc = subprocess.Popen(
                V13_CMD,
                stdout=out_f,
                stderr=out_f,
                env=env,
                cwd=str(PROJECT),
            )

        write_file(
            DECISION,
            msg_prefix + f"v13 launched on GPU 0, PID={proc.pid}. Log: {log_v13}"
        )
        return

    # Inconclusive — metrics in ambiguous zone
    msg = (
        f"Status at epoch {cur_epoch}: v12a={fh_a:.2f}°, v12b={fh_b:.2f}°.\n"
        f"Both between 15.5-16.0°. Results ambiguous — continuing to monitor."
    )
    write_file(STATUS, msg)


if __name__ == "__main__":
    main()
