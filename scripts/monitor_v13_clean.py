#!/usr/bin/env python3
"""
Auto-monitor for v13_clean → v14 pipeline.

Checks v13_clean log every 15 minutes.
After epoch 70: if best rotation hasn't improved in 20 epochs, kill v13_clean and launch v14.

Usage:
    nohup my_venv/bin/python scripts/monitor_v13_clean.py > outputs/logs/monitor_v13_clean.log 2>&1 &
"""

import os, re, time, subprocess, signal

LOG = "outputs/logs/hybrid_v13_clean.log"
V14_LOG = "outputs/logs/hybrid_v14.log"
BEST_CKPT = "models/semgcn_hybrid_v13_clean_best_rot.pth"
CHECK_INTERVAL = 900  # 15 minutes
MIN_EPOCH = 70        # Don't act before this epoch
PATIENCE = 20         # Kill if no improvement in this many epochs

def parse_log():
    """Parse epoch lines, return list of (epoch, rot_fh)."""
    if not os.path.exists(LOG):
        return []
    results = []
    with open(LOG) as f:
        for line in f:
            if not line.startswith("Epoch"):
                continue
            ep_match = re.search(r'Epoch \[\s*(\d+)/\d+\]', line)
            rot_match = re.search(r'Rot:\s+([\d.]+)°', line)
            if ep_match and rot_match:
                results.append((int(ep_match.group(1)), float(rot_match.group(1))))
    return results

def find_v13_clean_pid():
    """Find main PID of v13_clean training process."""
    try:
        out = subprocess.check_output(
            "ps aux | grep 'hybrid_v13_clean' | grep -v grep | grep -v monitor",
            shell=True, text=True)
        for line in out.strip().split('\n'):
            parts = line.split()
            if parts:
                return int(parts[1])
    except (subprocess.CalledProcessError, ValueError):
        return None
    return None

def kill_v13_clean():
    """Kill v13_clean and all its workers."""
    try:
        out = subprocess.check_output(
            "ps aux | grep 'hybrid_v13_clean' | grep -v grep | grep -v monitor",
            shell=True, text=True)
        pids = []
        for line in out.strip().split('\n'):
            parts = line.split()
            if parts:
                pids.append(int(parts[1]))
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        print(f"  Killed {len(pids)} v13_clean processes")
        time.sleep(5)
    except subprocess.CalledProcessError:
        print("  No v13_clean processes found")

def launch_v14():
    """Launch v14 on GPU 1 (where v13_clean was running)."""
    cmd = (
        "CUDA_VISIBLE_DEVICES=1 nohup my_venv/bin/python scripts/train_hybrid_rgb_gcn.py "
        "--tag hybrid_v14 --epochs 200 --batch-size 128 "
        "--cnn-backbone resnet50 --use-augmented "
        "--img-proj-dim 512 "
        f"--init-from {BEST_CKPT} "
        "--lambda-rot 5.0 --use-weighted-rot "
        "--lambda-fk 0 --lambda-bmc 0 "
        "--skip-pos-loss "
        "--rot-targets data/rotation_targets_blended.npy "
        "--img-dropout 0.2 "
        "--phase2-epoch 1 --phase3-epoch 150 "
        "--lr-fusion 5e-4 --lr-cnn 2e-5 "
        "--lr-gcn-p2 0 --lr-cnn-p2 2e-5 --lr-fusion-p2 5e-4 "
        "--ih-rot-weight 0 --wrist-rot-weight 0 "
        f"> {V14_LOG} 2>&1 &"
    )
    print(f"  Launching v14:\n  {cmd}")
    subprocess.Popen(cmd, shell=True, cwd="/home/user/Documents/Handpose_project")
    print("  v14 launched!")

def main():
    print(f"=== v13_clean → v14 Monitor ===")
    print(f"  Check interval: {CHECK_INTERVAL}s")
    print(f"  Min epoch: {MIN_EPOCH}, Patience: {PATIENCE}")
    print(f"  Log: {LOG}")
    print(f"  Best ckpt: {BEST_CKPT}")
    print()

    while True:
        results = parse_log()

        if not results:
            print(f"[{time.strftime('%H:%M')}] No epochs yet, waiting...")
            time.sleep(CHECK_INTERVAL)
            continue

        current_epoch = results[-1][0]
        current_rot = results[-1][1]

        # Find best rotation and when it occurred
        best_rot = min(r[1] for r in results)
        best_epoch = [r[0] for r in results if r[1] == best_rot][-1]
        epochs_since_best = current_epoch - best_epoch

        print(f"[{time.strftime('%H:%M')}] Epoch {current_epoch}/200  "
              f"Rot={current_rot:.1f}°  Best={best_rot:.1f}° (ep{best_epoch})  "
              f"Stale={epochs_since_best} epochs")

        # Check if v13_clean is even still running
        pid = find_v13_clean_pid()
        if pid is None and current_epoch < 200:
            print("  v13_clean not running! It may have crashed or been killed externally.")
            print("  Launching v14 from best checkpoint...")
            launch_v14()
            break

        # Training finished naturally
        if current_epoch >= 200:
            print(f"  v13_clean completed all 200 epochs! Best={best_rot:.1f}°")
            print("  Launching v14...")
            launch_v14()
            break

        # Check plateau after MIN_EPOCH
        if current_epoch >= MIN_EPOCH and epochs_since_best >= PATIENCE:
            print(f"  >>> PLATEAU DETECTED at epoch {current_epoch}")
            print(f"  >>> Best was {best_rot:.1f}° at epoch {best_epoch} ({epochs_since_best} epochs ago)")
            print(f"  >>> Killing v13_clean and launching v14...")
            kill_v13_clean()
            time.sleep(10)
            launch_v14()
            break

        time.sleep(CHECK_INTERVAL)

    print("\n=== Monitor done ===")

if __name__ == "__main__":
    main()
