# Monitoring Training from Your MacBook

Connect via the ngrok TCP tunnel (Tailscale was blocked by network firewall).
Active runs as of 2026-05-24: **v37** (GPU 0) and **v38** (GPU 1).

---

## SSH connection (from your Mac)

```bash
ssh user@0.tcp.jp.ngrok.io -p 27634
```

Tunnel URL: `tcp://0.tcp.jp.ngrok.io:27634` → forwards to `localhost:22` on the Linux box.

Verify tunnel is alive (from Linux):
```bash
pgrep ngrok && curl -s http://localhost:4040/api/tunnels | python3 -m json.tool | grep public_url
```

If the tunnel dies, restart from Linux:
```bash
nohup ngrok tcp 22 > /tmp/ngrok.log 2>&1 &
sleep 3
curl -s http://localhost:4040/api/tunnels | python3 -m json.tool | grep public_url
```

---

## Monitor commands (after SSH'ing in)

### Quick snapshot of everything
```bash
bash ~/Documents/Handpose_project/scripts/monitor.sh
```
Shows: GPU usage, active jobs, per-run epoch/MPJPE/Rot, **last 3 epochs with posdistill + grad lines**, recent metrics, disk.

### Auto-refresh every 30 seconds
```bash
watch -n 30 bash ~/Documents/Handpose_project/scripts/monitor.sh
```
Ctrl-C stops the watch (does NOT stop training).

### Tail a specific run's log live
```bash
# v37 (GPU 0)
tail -F ~/Documents/Handpose_project/outputs/logs/hybrid_v37_pa_distill_fixed.log

# v38 (GPU 1)
tail -F ~/Documents/Handpose_project/outputs/logs/hybrid_v38_clean_distill.log
```

### Tail BOTH at once (split between two terminal panes recommended)
```bash
tail -F ~/Documents/Handpose_project/outputs/logs/hybrid_v3{7,8}*.log
```
The output prefixes each block with `==> filename <==` so you can tell them apart.

### Just see epoch summaries (skip progress bars)
```bash
grep -E "^Epoch \[" ~/Documents/Handpose_project/outputs/logs/hybrid_v37_pa_distill_fixed.log | tail -20
grep -E "^Epoch \[" ~/Documents/Handpose_project/outputs/logs/hybrid_v38_clean_distill.log | tail -20
```

### Watch posdistill specifically (the HaMeR distillation loss)
```bash
grep "posdistill=" ~/Documents/Handpose_project/outputs/logs/hybrid_v38_clean_distill.log | tail -10
```

### Latest training chart PNG (when an epoch completes)
- v37: `outputs/plots/semgcn_hybrid_v37_pa_distill_fixed_training.png`
- v38: `outputs/plots/semgcn_hybrid_v38_clean_distill_training.png`

On VS Code Remote-SSH, click to preview. From plain terminal, `scp` to your Mac first.

---

## One-shot from Mac (no SSH session needed)

```bash
ssh user@0.tcp.jp.ngrok.io -p 27634 'bash ~/Documents/Handpose_project/scripts/monitor.sh'
```

Want auto-refresh from your Mac directly? Run on your Mac:
```bash
while true; do
  clear
  ssh user@0.tcp.jp.ngrok.io -p 27634 'bash ~/Documents/Handpose_project/scripts/monitor.sh'
  sleep 30
done
```

---

## What's safe to type

Safe (just reads files):
- `bash ~/Documents/Handpose_project/scripts/monitor.sh`
- `tail -F ~/Documents/Handpose_project/outputs/logs/*.log`
- `cat`, `less`, `grep` on logs
- `nvidia-smi`
- `ps aux | grep train`
- `git status`, `git log`

**Avoid typing** (each can break a running experiment):
- `rm ...`, `rm -rf ...` — deletes files
- `kill <pid>`, `pkill ...` — stops training
- `bash launch_*.sh` — starts a NEW run that fights for GPU
- `git reset --hard`, `git checkout -- ...` — discards working changes

If you accidentally start something, just `Ctrl-C`. Training processes are PID-tracked
so closing the terminal does not stop them (started with nohup).

---

## Stopping a specific training run

If you DO want to stop something (e.g., kill v37 before Phase 3 explosion at ep 100):

```bash
# Find PID
ps aux | grep "train_hybrid_rgb_gcn" | grep -v grep | grep "v37" | awk '{print $2}'
# Kill (use the PID printed above)
kill -TERM <pid>
sleep 5
# If still alive:
kill -9 <pid>
```

---

## SSH disconnect ≠ training stop

Training was launched with `nohup`. Laptop sleep / WiFi drop / closing the terminal
all leave training running on the Linux box. Reconnect any time.

---

## If ngrok ever stops working

Free-tier ngrok tunnels can rotate URLs on restart. Re-check the URL after any restart:
```bash
curl -s http://localhost:4040/api/tunnels | python3 -m json.tool | grep public_url
```

Update the SSH command on your Mac with the new URL/port.
