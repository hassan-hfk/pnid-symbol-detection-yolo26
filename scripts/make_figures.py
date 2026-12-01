"""Charts for the README from the aggregated CSVs in results/ (no images, no dataset needed)."""
import csv, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(ROOT / "results" / "test_whole_sheets.csv")))
classes = ["valve", "general", "instrumentation", "arrow", "tank", "pump", "inlet/outlet"]
sources = [("dpid", "Dataset-PID (synthetic)", "#4c7bd9"), ("syn", "PID2Graph Synthetic", "#1f9e77"),
           ("open", "OPEN100 (real drawings)", "#d9822b")]
fig, ax = plt.subplots(figsize=(10, 4.2), dpi=130)
w = 0.26
for i, (src, label, col) in enumerate(sources):
    xs, ys = [], []
    for j, c in enumerate(classes):
        r = next((r for r in rows if r["source"] == src and r["class"] == c), None)
        if r:
            xs.append(j + (i - 1) * w); ys.append(float(r["F1"]))
    ax.bar(xs, ys, w, label=label, color=col)
ax.set_xticks(range(len(classes)), classes)
ax.set_ylim(0, 1.05); ax.set_ylabel("F1 (IoU 0.5, whole drawings)")
ax.set_title("Held-out test drawings: F1 per class and source")
ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, loc="lower left")
ax.annotate("pump: 0 / 6 found\non real drawings", xy=(5 + w, 0.01), xytext=(4.2, 0.35),
            arrowprops=dict(arrowstyle="->", color="#555"), fontsize=9, color="#333")
fig.tight_layout(); fig.savefig(ROOT / "docs" / "images" / "f1_by_source.png"); print("ok")
