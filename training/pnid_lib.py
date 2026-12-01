# ---- shared code (also pasted into the notebook) ----
import os, math, random, glob, json, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, cv2

CLASSES = ['valve', 'general', 'instrumentation', 'arrow', 'tank', 'pump', 'inlet/outlet']
CID = {c: i for i, c in enumerate(CLASSES)}
DROP = {'background', 'connector', 'crossing', 'border_node'}
RARE = {CID['tank'], CID['pump'], CID['inlet/outlet']}
SOURCES = {'Dataset PID': 'dpid', 'PID2Graph Synthetic': 'syn', 'PID2Graph OPEN100': 'open'}
NS = '{http://graphml.graphdrawing.org/xmlns}'

def parse_graphml(path):
    """Return [(class_id, x0, y0, x1, y1)], unknown labels. Box keys appear as long (d1-d4) or double (d5-d8): read by attr.name."""
    root = ET.parse(path).getroot()
    keys = {k.get('id'): k.get('attr.name') for k in root.findall(NS + 'key')}
    boxes, unknown = [], []
    for node in root.iter(NS + 'node'):
        d = {keys.get(x.get('key')): x.text for x in node.findall(NS + 'data')}
        lab = (d.get('label') or '').strip()
        if lab in DROP:
            continue
        if lab not in CID:
            unknown.append(lab); continue
        try:
            x0, y0, x1, y1 = (float(d[k]) for k in ('xmin', 'ymin', 'xmax', 'ymax'))
        except (KeyError, TypeError, ValueError):
            unknown.append(lab + ':nobox'); continue
        if x1 > x0 and y1 > y0:
            boxes.append((CID[lab], x0, y0, x1, y1))
    return boxes, unknown

def tile_starts(L, T, overlap):
    """Evenly spread tile origins along one axis; first at 0, last flush with the edge."""
    if L <= T:
        return [0]
    n = math.ceil((L - T) / (T * (1 - overlap))) + 1
    return [round(i * (L - T) / (n - 1)) for i in range(n)]

def tile_drawing(job):
    """Cut one drawing into tiles, write PNG + YOLO txt. Returns list of tile records."""
    img_path, gml_path, src, did, split, out, T, ov, min_vis, keep_empty, seed = job
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return [{'error': img_path}]
    H, W = img.shape
    boxes, _ = parse_graphml(gml_path)
    rng = random.Random(f'{seed}-{src}-{did}')
    recs = []
    for ty in tile_starts(H, T, ov):
        for tx in tile_starts(W, T, ov):
            lines, cls_in = [], set()
            for c, x0, y0, x1, y1 in boxes:
                cx0, cy0 = max(x0, tx), max(y0, ty)
                cx1, cy1 = min(x1, tx + T), min(y1, ty + T)
                if cx1 <= cx0 or cy1 <= cy0:
                    continue
                if (cx1 - cx0) * (cy1 - cy0) < min_vis * (x1 - x0) * (y1 - y0):
                    continue  # mostly cut off: not labelled in this tile
                # normalise by T (tiles are padded to T x T)
                lines.append(f'{c} {((cx0+cx1)/2-tx)/T:.6f} {((cy0+cy1)/2-ty)/T:.6f} {(cx1-cx0)/T:.6f} {(cy1-cy0)/T:.6f}')
                cls_in.add(c)
            if not lines and split != 'test' and rng.random() > keep_empty:
                continue
            crop = np.full((T, T), 255, np.uint8)
            part = img[ty:ty + T, tx:tx + T]
            crop[:part.shape[0], :part.shape[1]] = part
            name = f'{src}_{did}_{tx}_{ty}'
            ip = Path(out) / 'images' / split / f'{name}.png'
            lp = Path(out) / 'labels' / split / f'{name}.txt'
            cv2.imwrite(str(ip), crop, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            lp.write_text('\n'.join(lines) + ('\n' if lines else ''))
            recs.append({'img': str(ip), 'src': src, 'drawing': did, 'split': split,
                         'n': len(lines), 'classes': sorted(cls_in)})
    return recs

def make_split(drawings, open_val, open_test, val_frac=0.1, test_frac=0.1):
    """By-drawing split. Synthetic sources: stratified by symbol count (sorted, every 10th to val/test).
    OPEN100: fixed sheet lists so tank / pump / inlet-outlet appear in every split."""
    split = {}
    for src in ('dpid', 'syn'):
        ds = sorted([d for d in drawings if d['src'] == src], key=lambda d: (d['n'], d['id']))
        k = round(1 / val_frac)
        for i, d in enumerate(ds):
            r = i % k
            split[(src, d['id'])] = 'val' if r == k - 2 else ('test' if r == k - 1 else 'train')
    for d in drawings:
        if d['src'] == 'open':
            split[('open', d['id'])] = 'val' if d['id'] in open_val else ('test' if d['id'] in open_test else 'train')
    return split

# ---------- full-sheet (sliced) inference + scoring ----------
def merge_boxes(b, s, c, iou=0.5, contain=0.8):
    """Class-wise NMS, then drop a box mostly contained in a higher-score box of the same class (tile-edge fragments)."""
    import torch, torchvision
    if len(b) == 0:
        return b, s, c
    bt, st, ct = torch.tensor(b, dtype=torch.float32), torch.tensor(s), torch.tensor(c)
    keep = torchvision.ops.batched_nms(bt, st, ct, iou).numpy()
    b, s, c = b[keep], s[keep], c[keep]
    order = np.argsort(-s); b, s, c = b[order], s[order], c[order]
    alive = np.ones(len(b), bool)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    for i in range(len(b)):
        if not alive[i]:
            continue
        j = np.arange(i + 1, len(b))
        j = j[alive[j] & (c[j] == c[i])]
        if len(j) == 0:
            continue
        iw = np.clip(np.minimum(b[j, 2], b[i, 2]) - np.maximum(b[j, 0], b[i, 0]), 0, None)
        ih = np.clip(np.minimum(b[j, 3], b[i, 3]) - np.maximum(b[j, 1], b[i, 1]), 0, None)
        alive[j[(iw * ih) >= contain * area[j]]] = False
    return b[alive], s[alive], c[alive]

def predict_sheet(model, img_gray, T, ov, conf=0.25, batch=16):
    H, W = img_gray.shape
    tiles, origins = [], []
    for ty in tile_starts(H, T, ov):
        for tx in tile_starts(W, T, ov):
            crop = np.full((T, T), 255, np.uint8)
            part = img_gray[ty:ty + T, tx:tx + T]
            crop[:part.shape[0], :part.shape[1]] = part
            tiles.append(cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)); origins.append((tx, ty))
    B, S, C = [], [], []
    for i in range(0, len(tiles), batch):
        res = model.predict(tiles[i:i + batch], imgsz=T, conf=conf, verbose=False)
        for r, (tx, ty) in zip(res, origins[i:i + batch]):
            xy = r.boxes.xyxy.cpu().numpy()
            if len(xy):
                xy[:, [0, 2]] += tx; xy[:, [1, 3]] += ty
                B.append(xy); S.append(r.boxes.conf.cpu().numpy()); C.append(r.boxes.cls.cpu().numpy().astype(int))
    if not B:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    return merge_boxes(np.concatenate(B), np.concatenate(S), np.concatenate(C))

def iou_matrix(a, b):
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)

def score_sheet(pb, ps, pc, gt, iou_thr=0.5):
    """Greedy per-class matching. Returns {class_id: [tp, fp, fn]}."""
    out = {}
    g = np.array([x[1:] for x in gt], float).reshape(-1, 4); gc = np.array([x[0] for x in gt], int)
    for c in range(len(CLASSES)):
        P, Sx, G = pb[pc == c], ps[pc == c], g[gc == c]
        tp = 0
        if len(P) and len(G):
            P = P[np.argsort(-Sx)]
            m = iou_matrix(P, G); used = np.zeros(len(G), bool)
            for i in range(len(P)):
                j = np.where(~used & (m[i] >= iou_thr))[0]
                if len(j):
                    used[j[np.argmax(m[i, j])]] = True; tp += 1
        out[c] = [tp, len(P) - tp, len(G) - tp]
    return out
