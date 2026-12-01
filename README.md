# P&ID Symbol Detection with YOLO26

**A YOLO26s detector for engineering-drawing (P&ID) symbols, trained on the public PID2Graph dataset. mAP50 0.994 / mAP50-95 0.965, plus an honest look at the gap on real drawings.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO26s-111F68)
![GPU](https://img.shields.io/badge/trained%20on-RTX%20A6000%20(RunPod)-76B900?logo=nvidia&logoColor=white)
![License](https://img.shields.io/badge/code-MIT-green)

![Prediction on a real OPEN100 drawing](docs/images/open100_prediction.jpg)

*Held-out real drawing from OPEN100 (PID2Graph test split): valves, instruments, arrows, tanks and off-page connectors detected on a full sheet, using the same 1024 px tiling as in training.*

---

## At a glance

**The problem.** Piping and instrumentation diagrams (P&IDs) are the master documents of every process plant, but most exist only as PDFs or scans. Digitising them starts with finding every symbol (valves, instruments, pumps, tanks, connectors) on a sheet of about 7,000 × 4,500 px, where a symbol can be 30 px wide.

**What I built.** A complete, resumable training pipeline:
- PID2Graph download with an MD5 check
- GraphML → YOLO conversion
- overlap tiling with rare-class oversampling
- auto batch size from VRAM and auto workers from RAM
- crash-safe training with clean stop and resume
- tile-level and **whole-drawing** evaluation

It runs on a RunPod GPU over SSH or as a Kaggle notebook on 2× T4.

**Key results** (held-out test split, split by drawing):

| Metric | Value |
|---|---:|
| Validation mAP50 / mAP50-95 (best epoch) | **0.994 / 0.965** |
| Validation precision / recall | 0.982 / 0.988 |
| Test-tile mAP50-95 (valve / general / instrument) | 0.989 / 0.982 / 0.986 |
| Whole-drawing F1, all classes (IoU 0.5) | 0.93–1.00 |
| Whole-drawing F1 on **real** OPEN100 drawings | 0.86–1.00, **pump 0.0** |

**Role.** Designed and built as project lead at DPI Systems (P&ID digitisation proof of concept). Published here on public data only.

---

## How it works

```mermaid
flowchart LR
  Z[Zenodo PID2Graph<br/>9.3 GB, CC BY-SA 4.0] -->|aria2 x16, MD5| U[762 drawings<br/>+ GraphML]
  U --> P[parse_graphml<br/>7 symbol classes<br/>drop connector/crossing]
  P --> S[split by drawing<br/>train 608 / val 77 / test 77]
  S --> T[tile 1024 px, 25 % overlap<br/>keep 10 % empty tiles<br/>oversample OPEN100 x15, rare x3]
  T --> TR[YOLO26s train<br/>imgsz 1024, batch 48<br/>patience 40]
  TR --> E1[tile eval<br/>per-class mAP]
  TR --> E2[whole-drawing eval<br/>tile -> stitch -> NMS<br/>P / R / F1 per source]
```

| Step | Detail |
|---|---|
| Data | PID2Graph: Dataset-PID (500 synthetic), PID2Graph Synthetic (250), OPEN100 (12 real drawings) |
| Classes | valve, general, instrumentation, arrow, tank, pump, inlet/outlet (connector, crossing and background dropped) |
| Split | by drawing: Dataset-PID 400/50/50, Synthetic 200/25/25, OPEN100 8/2/2 (fixed val and test drawings) |
| Tiles | 1024 × 1024, 25 % overlap; a box is labelled in a tile only if enough of it is visible; 26,383 train tiles (with repeats), 2,800 val, 4,077 test |
| Imbalance | real OPEN100 tiles repeated ×15, tiles with tank / pump / inlet-outlet ×3 |
| Training | YOLO26s from COCO weights, 100 epochs max, early stopped (65 run), batch 48, AMP, 1× RTX A6000 48 GB (RunPod) |
| Whole-drawing inference | same tiling, boxes mapped back to page coordinates, cross-tile NMS, matched one-to-one to GT at IoU 0.5 |

**Engineering details worth noting** (`training/pnid_runpod.py`, `train_guard.py`):
- **Auto batch from VRAM** (24 GB → 24, 48 GB → 48). An out-of-memory error retries with a smaller batch. Workers come from free RAM.
- **Training runs in a child process** with a guard. `touch STOP` ends cleanly after the current epoch; re-running `run.sh` resumes, and `--extra-epochs N` continues a finished run as a new run.
- **Live log lines** every ~5 % of an epoch (losses, it/s, GPU memory, ETA), readable over SSH with `tail -f`.
- **Kaggle resume:** a Kaggle `last.pt` can be imported to continue on RunPod.

---

## Deep dive

### Results by source: the domain gap

![F1 by source](docs/images/f1_by_source.png)

- On synthetic drawings (Dataset-PID, PID2Graph Synthetic) the detector is close to perfect: F1 0.96–1.00, recall 1.0 on every class.
- On **real** OPEN100 drawings, precision drops to 0.82–0.84 for valves and instruments (false positives on text and line junctions). **Pumps are missed completely (0 / 6).**
- OPEN100 contributes only 8 training drawings, and its pumps are drawn differently from the synthetic ones. Oversampling (×15) helps the other classes but cannot invent a pump style the model has never seen.

**Lesson:** a 0.99 mAP on a mostly synthetic validation set says little about real sheets. Always report a real-drawing column, and fix the gap with data (a few real labelled sheets), not more epochs.

### Per-class tile metrics (test tiles)

| Class | mAP50 | mAP50-95 |
|---|---:|---:|
| valve | 0.995 | 0.989 |
| general | 0.992 | 0.982 |
| instrumentation | 0.995 | 0.986 |
| arrow | 0.995 | 0.878 |
| tank | 0.985 | 0.982 |
| pump | 0.893 | 0.893 |
| inlet/outlet | 0.995 | 0.955 |

Arrows have the lowest mAP50-95: they are tiny (often < 20 px) and their GT boxes are loose, so localisation at high IoU is noisy, not detection.

### Limitations
- OPEN100 has only 12 drawings (2 in test), so its per-class numbers rest on tens of boxes.
- PID2Graph annotates symbols at class level only (no valve subtypes) and has no text labels. A production system needs a symbol classifier on top (see the companion repo `pnid-symnet-open-set-symbols`) and OCR.
- Trained once (no seeds or variance).

---

## Results

| Training curves | Precision-recall |
|---|---|
| ![curves](docs/images/training_curves.jpg) | ![pr](docs/images/pr_curve.jpg) |

| Normalised confusion matrix | Label statistics |
|---|---|
| ![cm](docs/images/confusion_matrix_normalized.jpg) | ![labels](docs/images/label_stats.jpg) |

![val predictions](docs/images/val_predictions.jpg)

*Validation tiles with predictions.*

CSV outputs: `results/results.csv` (per epoch), `results/test_tiles_per_class.csv`, `results/test_whole_sheets.csv`, `results/args.yaml`, `results/train.log`.

---

## Quickstart

```bash
pip install ultralytics==8.4.* opencv-python numpy

# Inference with the released weights on a tile or page
yolo predict model=weights/yolo26s_pid2graph_7cls_best.pt source=my_drawing.png imgsz=1024

# Full pipeline on a GPU box (RunPod, any Linux with CUDA)
export PNID_ROOT=/workspace/pnid          # where data, tiles and runs go
bash training/run.sh                      # download -> tiles -> train -> eval; re-run to resume
touch $PNID_ROOT/STOP                     # clean stop after the current epoch

# Kaggle: open notebooks/PNID_YOLO26s_Kaggle_2xT4.ipynb (2x T4, internet on)
# Dataset only:
bash scripts/download_pid2graph.sh ~/Datasets/PID2Graph
python scripts/pid2graph_stats.py ~/Datasets/PID2Graph/PID2Graph
```

## Repository structure

```
training/        RunPod pipeline: pnid_runpod.py (stages), pnid_lib.py (GraphML, tiling, eval), train_guard.py, run.sh, mon.sh
notebooks/       Kaggle 2x T4 version of the same pipeline
scripts/         download_pid2graph.sh (parallel, resumable, MD5-checked), pid2graph_stats.py, make_figures.py
results/         per-epoch metrics, per-class tile metrics, whole-drawing metrics, args, training log
weights/         yolo26s_pid2graph_7cls_best.pt (19.5 MB)
docs/images/     figures used in this README
```

## Credits and licences
- **PID2Graph**: Stürmer et al., *Transforming Engineering Diagrams: A Novel Approach for P&ID Digitization using Transformers*, Zenodo record [14803338](https://zenodo.org/records/14803338), **CC BY-SA 4.0**. The OPEN100 drawings are by the Energy Impact Center (OPEN100 project). The example images in `docs/images/` are derived from PID2Graph and shared under CC BY-SA 4.0.
- **Ultralytics YOLO26**: AGPL-3.0. The released weights are a fine-tune of `yolo26s.pt` on PID2Graph, so they are subject to AGPL-3.0 (Ultralytics) and CC BY-SA 4.0 (training data).
- Code in this repository: MIT (see `LICENSE`).
