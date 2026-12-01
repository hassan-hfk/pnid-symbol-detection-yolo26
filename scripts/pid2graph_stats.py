#!/usr/bin/env python3
"""
Dry run of pid2graph_to_yolo.py: counts what the tiled dataset WILL contain,
without writing any images. Reads only the .graphml files and the image headers,
so it takes about a minute on the full PID2Graph set.

Reports:
  - number of training classes (1: "symbol") and the family breakdown
  - number of drawings, number of 640x640 tiles, number of box annotations, per split
  - unique symbols in the original drawings (before tiling)
  - approx disk size and training time per epoch / per run

Uses the same defaults and the same tiling math as pid2graph_to_yolo.py, so pass the
same flags you will use for the real conversion.

Usage:
  python pid2graph_stats.py --src "/path/PID2Graph/PID2Graph/Complete"
  python pid2graph_stats.py --src ... --exclude-families pump,tank
  # after the first real epoch, put in the measured speed (images/second):
  python pid2graph_stats.py --src ... --yolo-ips 160 --rfdetr-ips 50
"""
import argparse, glob, hashlib, os, sys, collections
import xml.etree.ElementTree as ET
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
NS = {"g": "http://graphml.graphdrawing.org/xmlns"}
SYMBOL_FAMILIES = ["valve", "instrumentation", "general", "tank", "pump", "arrow", "inlet/outlet"]
SUBSETS = {"Dataset PID": "dpid", "PID2Graph OPEN100": "open100", "PID2Graph Synthetic": "synth"}
KB_PER_TILE = 46          # measured on sample tiles (640x640 RGB PNG)


def load_symbols(path, W, H):
    root = ET.parse(path).getroot()
    keys = {k.get("id"): k.get("attr.name") for k in root.findall("g:key", NS)}
    raw_labels = collections.Counter()
    out = []
    for n in root.find("g:graph", NS).findall("g:node", NS):
        d = {keys[x.get("key")]: x.text for x in n.findall("g:data", NS)}
        fam = d.get("label")
        raw_labels[fam] += 1
        if fam not in SYMBOL_FAMILIES:
            continue
        try:
            x0, y0, x1, y1 = (float(d[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
        except (KeyError, TypeError, ValueError):
            continue
        x0, x1 = sorted((x0, x1)); y0, y1 = sorted((y0, y1))
        x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)
        if x1 - x0 < 2 or y1 - y0 < 2 or (x1 - x0) * (y1 - y0) > 0.5 * W * H:
            continue
        out.append((fam, (x0, y0, x1, y1)))
    return out, raw_labels


def stable_rand(*parts):
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def tile_starts(length, tile, stride, shift=0):
    if length <= tile:
        return [0]
    s = list(range(min(shift, length - tile), length - tile + 1, stride))
    if s[0] != 0:
        s.insert(0, 0)
    if s[-1] != length - tile:
        s.append(length - tile)
    return s


def count_drawing(gml, img, tag, did, a):
    split = ("valid" if did in a.open100_valid else "train") if tag == "open100" else \
            ("valid" if stable_rand("split", tag, did) < a.valid_frac else "train")
    with Image.open(img) as im:                   # header only, no pixel decode
        W, H = im.size
    syms, raw = load_symbols(gml, W, H)
    res = {"split": split, "tiles": 0, "boxes": collections.Counter(), "unique": collections.Counter(), "raw": raw}
    if not syms:
        return res
    for fam, _ in syms:
        res["unique"][fam] += 1
    longs = sorted(max(b[2] - b[0], b[3] - b[1]) for _, b in syms)
    base = min(max(a.target_px / longs[len(longs) // 2], a.min_scale), a.max_scale)
    if split == "train" and a.exclude:
        syms = [s for s in syms if s[0] not in a.exclude]

    T, stride = a.tile, max(1, int(a.tile * (1 - a.overlap)))
    reps = a.open100_repeats if (tag == "open100" and split == "train") else 1
    for zoom in a.scales:
        for rep in range(reps):
            s = base * zoom
            if split == "train" and a.jitter > 0:
                s *= 1 + a.jitter * (2 * stable_rand("jit", tag, did, zoom, rep) - 1)
            shift = (rep * stride) // reps
            sw, sh = max(1, round(W * s)), max(1, round(H * s))
            boxes = [(f, tuple(v * s for v in b)) for f, b in syms]
            for ty in tile_starts(sh, T, stride, shift):
                for tx in tile_starts(sw, T, stride, shift):
                    inside = collections.Counter()
                    for f, (x0, y0, x1, y1) in boxes:
                        cx0, cy0, cx1, cy1 = max(x0, tx), max(y0, ty), min(x1, tx + T), min(y1, ty + T)
                        if cx1 <= cx0 or cy1 <= cy0:
                            continue
                        vis = (cx1 - cx0) * (cy1 - cy0) / ((x1 - x0) * (y1 - y0))
                        if vis >= a.min_vis and cx1 - cx0 >= 3 and cy1 - cy0 >= 3:
                            inside[f] += 1
                    if not inside and stable_rand("empty", tag, did, zoom, tx, ty) > a.keep_empty:
                        continue
                    res["tiles"] += 1
                    res["boxes"] += inside
    return res


def hours(n_imgs, epochs, ips):
    return n_imgs * epochs / ips / 3600


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="PID2Graph/Complete folder")
    # --- same defaults as pid2graph_to_yolo.py ---
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--target-px", type=float, default=60)
    ap.add_argument("--scales", default="1,0.5")
    ap.add_argument("--jitter", type=float, default=0.2)
    ap.add_argument("--min-scale", type=float, default=0.2)
    ap.add_argument("--max-scale", type=float, default=4.0)
    ap.add_argument("--min-vis", type=float, default=0.4)
    ap.add_argument("--keep-empty", type=float, default=0.1)
    ap.add_argument("--valid-frac", type=float, default=0.05)
    ap.add_argument("--open100-valid", default="8,9,10,11")
    ap.add_argument("--open100-repeats", type=int, default=4)
    ap.add_argument("--exclude-families", default="")
    ap.add_argument("--subsets", default="Dataset PID,PID2Graph OPEN100,PID2Graph Synthetic")
    # --- training time assumptions (images/second while training, RTX 4090 class GPU) ---
    ap.add_argument("--yolo-ips", type=float, default=140, help="YOLO26-M train speed, img/s")
    ap.add_argument("--rfdetr-ips", type=float, default=45, help="RF-DETR-M train speed, img/s")
    ap.add_argument("--yolo-epochs", type=int, default=100)
    ap.add_argument("--rfdetr-epochs", type=int, default=50)
    a = ap.parse_args()
    a.scales = [float(z) for z in a.scales.split(",") if z.strip()]
    a.open100_valid = {s.strip() for s in a.open100_valid.split(",") if s.strip()}
    a.exclude = {s.strip() for s in a.exclude_families.split(",") if s.strip()}

    per = collections.defaultdict(lambda: {"drawings": 0, "tiles": 0, "boxes": collections.Counter()})
    unique, raw = collections.Counter(), collections.Counter()
    missing = 0
    for sub in [s.strip() for s in a.subsets.split(",") if s.strip()]:
        tag = SUBSETS[sub]
        gmls = sorted(glob.glob(os.path.join(a.src, sub, "*.graphml")),
                      key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
        print(f"reading {sub}: {len(gmls)} drawings", flush=True)
        for g in gmls:
            stem = os.path.splitext(g)[0]
            imgs = [p for p in (stem + ".png", stem + ".jpg", stem + ".jpeg") if os.path.exists(p)]
            if not imgs:
                missing += 1
                continue
            r = count_drawing(g, imgs[0], tag, os.path.basename(stem), a)
            k = (r["split"], tag)
            per[k]["drawings"] += 1; per[k]["tiles"] += r["tiles"]; per[k]["boxes"] += r["boxes"]
            unique += r["unique"]; raw += r["raw"]

    line = "-" * 66
    print(f"\n{line}\nPID2Graph -> tiled one-class dataset ({a.tile}x{a.tile} px)\n{line}")
    if missing:
        print(f"! {missing} graphml files had no matching image and were skipped")
    print("Training classes : 1  (symbol)")
    print(f"Families inside  : {', '.join(SYMBOL_FAMILIES)}")
    if a.exclude:
        print(f"Left out of TRAIN: {', '.join(sorted(a.exclude))}")
    print(f"\n{'split':6s} {'subset':8s} {'drawings':>9s} {'tiles':>9s} {'boxes':>10s}")
    tot = collections.defaultdict(lambda: [0, 0, 0])
    for (split, tag), v in sorted(per.items()):
        nb = sum(v["boxes"].values())
        print(f"{split:6s} {tag:8s} {v['drawings']:9d} {v['tiles']:9d} {nb:10d}")
        tot[split][0] += v["drawings"]; tot[split][1] += v["tiles"]; tot[split][2] += nb
    for split in ("train", "valid"):
        d, t, b = tot[split]
        print(f"{split:6s} {'TOTAL':8s} {d:9d} {t:9d} {b:10d}")
    all_tiles = tot["train"][1] + tot["valid"][1]
    all_boxes = tot["train"][2] + tot["valid"][2]
    print(f"{'ALL':15s} {tot['train'][0] + tot['valid'][0]:9d} {all_tiles:9d} {all_boxes:10d}")

    print("\nBoxes per family (after tiling, train + valid):")
    fam_tot = collections.Counter()
    for v in per.values():
        fam_tot += v["boxes"]
    for f in SYMBOL_FAMILIES:
        print(f"  {f:16s} {fam_tot[f]:9d}")
    print(f"\nUnique symbols in the original drawings: {sum(unique.values())}"
          f"  (tiling repeats them: overlap + {len(a.scales)} zoom levels + OPEN100 repeats)")
    print("All node labels in the graphml (incl. non-symbols): " +
          ", ".join(f"{k}={v}" for k, v in raw.most_common()))

    n_train = tot["train"][1]
    gb = all_tiles * KB_PER_TILE / 1024 / 1024
    yh = hours(n_train, a.yolo_epochs, a.yolo_ips)
    rh = hours(n_train, a.rfdetr_epochs, a.rfdetr_ips)
    print(f"\nDisk for tiles   : about {gb:.1f} GB")
    print(f"Training time    : (assumed speeds; replace with the speed seen in epoch 1)")
    print(f"  YOLO26-M   {a.yolo_epochs:3d} epochs @ {a.yolo_ips:.0f} img/s : "
          f"{n_train / a.yolo_ips / 60:5.1f} min/epoch, {yh:5.1f} h per run")
    print(f"  RF-DETR-M  {a.rfdetr_epochs:3d} epochs @ {a.rfdetr_ips:.0f} img/s : "
          f"{n_train / a.rfdetr_ips / 60:5.1f} min/epoch, {rh:5.1f} h per run")
    print(f"  4 runs (both models, normal + leave-out): about {2 * (yh + rh):.0f} h on one GPU")
    print(line)


if __name__ == "__main__":
    main()
