# PNID YOLO26s training on RunPod (SSH only)

Same data, tiling (1024 px, 25% overlap) and split as the Kaggle notebook. 1 GPU. Everything under `/workspace` (network volume).

## Files
| File | What |
|---|---|
| `run.sh` | Launcher: installs missing packages, starts training in tmux, logs to `/workspace/train.log` |
| `pnid_runpod.py` | Pipeline: check → download (aria2 x16) → tiles → train → test eval |
| `pnid_lib.py`, `train_guard.py` | GraphML/tiling/eval code; training child + clean stop + live log lines |

## Auto settings
- Batch from VRAM: 24 GB → 24, 48 GB → 48 (override `--batch N`). Out of memory → smaller batch automatically.
- Workers: vCPUs − 2. Torch: the image's build is kept (Blackwell + torch < 2.7 gets cu128 wheels).

## Run
```bash
scp -P <PORT> -i ~/.ssh/id_ed25519 run.sh pnid_runpod.py pnid_lib.py train_guard.py root@<POD_IP>:/workspace/pnid/code/
ssh -p <PORT> -i ~/.ssh/id_ed25519 root@<POD_IP>
bash /workspace/pnid/code/run.sh            # 100 epochs; run again after any stop/restart = resume
```
Optional Kaggle resume: before the first run, upload Kaggle `last.pt` (+ `results.csv`, optional `pnid_tiles.tar` to skip the download) to `/workspace/pnid/import/`.

## Watch
| Command | Shows |
|---|---|
| `tail -f /workspace/train.log` | Line every ~5% of an epoch (losses, it/s, GPU mem, epoch ETA) + `=== EPOCH` line (losses, val P/R/mAP50/mAP50-95, epoch time, total ETA) |
| `tmux attach -t pnid` | Same, live (detach: Ctrl-b then d) |
| `watch -n 5 nvidia-smi` | GPU use / memory |
| `column -s, -t < /workspace/pnid/runs/yolo26s_1024_ov25/results.csv` | All epochs |

## Stop / continue
- Clean stop after the current epoch: `touch /workspace/pnid/STOP`. Resume: `bash /workspace/pnid/code/run.sh`.
- Change the total of an unfinished run: `bash /workspace/pnid/code/run.sh --epochs 150` (resumes with the new total).
- After all epochs finish: `bash /workspace/pnid/code/run.sh --extra-epochs 50` (new run `_cont1`).

## Outputs
`/workspace/pnid/runs/yolo26s_1024_ov25/`: `weights/best.pt`, `results.csv`, `test_tiles_per_class.csv`, `test_whole_sheets.csv`, plots.
Copy back: `scp -P <PORT> -r root@<POD_IP>:/workspace/pnid/runs/yolo26s_1024_ov25 .`
