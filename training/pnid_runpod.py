#!/usr/bin/env python
"""P&ID symbol detection: YOLO26s on PID2Graph, RunPod version (1 GPU).

Everything lives under ROOT (default /workspace/pnid, the network volume), so data, runs and checkpoints
survive pod restarts. Run it again after any stop or restart: it skips what is done and resumes training.

  python pnid_runpod.py                      # all stages: check, prep, train, eval
  python pnid_runpod.py --stage check        # GPU / CPU / disk check only
  python pnid_runpod.py --stage prep         # download + tiles only
  python pnid_runpod.py --stage eval         # evaluate the latest run only
  touch /workspace/pnid/STOP                 # clean stop after the current epoch is saved

Kaggle resume: put the Kaggle last.pt (and optionally results.csv, pnid_tiles.tar) in /workspace/pnid/import/.
"""
import argparse, os, sys, time, json, glob, shutil, subprocess, hashlib, urllib.request, collections, random, tarfile, fcntl
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pnid_lib import *                                   # noqa: F401,F403  (CLASSES, parse_graphml, tile_drawing, ...)
from train_guard import run_guarded, ckpt_state

# ---------------- fixed settings (same as the Kaggle notebook) ----------------
ZENODO_RECORD = '14803338'
TILE, OVERLAP, MIN_VISIBLE = 1024, 0.25, 0.60
KEEP_EMPTY = 0.10
OPEN100_REPEAT, RARE_REPEAT = 15, 3
PATIENCE, SEED = 40, 0
DEFAULT_EPOCHS = 100
OPEN100_VAL, OPEN100_TEST = {'3', '9'}, {'5', '8'}

ROOT = Path(os.environ.get('PNID_ROOT', '/workspace/pnid'))
DATA, RUNS, IMPORT, LOGS = ROOT / 'data', ROOT / 'runs', ROOT / 'import', ROOT / 'logs'
RAW_DIR, YOLO_DIR = DATA / 'raw', DATA / 'yolo'
STOP_FILE = ROOT / 'STOP'
T0 = time.time()

def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)

# ---------------- machine ----------------
def n_cpus():
    """CPUs this container may use (cgroup quota), not the host's count that os.cpu_count() reports."""
    try:
        q, per = open('/sys/fs/cgroup/cpu.max').read().split()
        if q != 'max':
            return max(1, int(q) // int(per))
    except Exception:
        pass
    try:
        q = int(open('/sys/fs/cgroup/cpu/cpu.cfs_quota_us').read())
        per = int(open('/sys/fs/cgroup/cpu/cpu.cfs_period_us').read())
        if q > 0:
            return max(1, q // per)
    except Exception:
        pass
    return len(os.sched_getaffinity(0))

def ram_gb():
    for f in ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes'):
        try:
            v = open(f).read().strip()
            if v != 'max' and int(v) < 1 << 50:
                return int(v) / 1e9
        except Exception:
            pass
    return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9

def auto_batch():
    """Batch from GPU memory at 1024 px: about one image per GB, multiple of 8, 8..64 (T4 16, A5000 24, A6000 48)."""
    try:
        import torch
        if torch.cuda.is_available():
            gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            return int(min(64, max(8, round(gb / 8) * 8)))
    except Exception:
        pass
    return 8

def auto_workers(batch):
    """Train dataloader workers that fit the container RAM limit. Each worker holds ~1.5 GB of its own, 4 prefetched
    batches and a mosaic image buffer of 8 x batch images (~3.2 MB per 1024 px image). Use at most half the
    RAM for them, at most CPUs - 2, at most 8. (57 GB, batch 48 -> 8 workers, ~27 GB)"""
    per = 1.5 + (4 + 8) * batch * 0.0032
    return int(max(2, min(n_cpus() - 2, 8, (0.5 * ram_gb()) // per)))

def stage_check(a):
    import torch, ultralytics
    log(f'ultralytics {ultralytics.__version__} | torch {torch.__version__} (CUDA {torch.version.cuda})')
    log(f'CPUs {n_cpus()} | RAM {ram_gb():.0f} GB | dataloader workers {a.workers} | batch {a.batch}')
    ROOT.mkdir(parents=True, exist_ok=True)
    log(f'free disk at {ROOT}: {shutil.disk_usage(ROOT).free/1e9:.0f} GB (needs ~25 GB for the first prep)')
    if not torch.cuda.is_available():
        log('WARNING: no CUDA GPU visible: training will run on CPU (only useful for a test)')
        return
    name = torch.cuda.get_device_name(0); cap = torch.cuda.get_device_capability(0)
    log(f'GPU {name} | {torch.cuda.get_device_properties(0).total_memory/1e9:.0f} GB | sm_{cap[0]}{cap[1]}')
    arch = torch.cuda.get_arch_list()
    if f'sm_{cap[0]}{cap[1]}' not in arch and cap[0] >= 12:
        sys.exit(f'This torch build has no kernels for sm_{cap[0]}{cap[1]} (Blackwell). Use a runpod/pytorch image with '
                 f'CUDA 12.8+, or: pip install -U torch torchvision --index-url https://download.pytorch.org/whl/cu128')
    x = torch.randn(256, 256, device='cuda'); (x @ x).sum().item()   # fails fast if kernels are missing
    log('GPU check OK')

# ---------------- data ----------------
def find_dirs():
    found = {}
    for folder in SOURCES:
        hits = [p for p in glob.glob(f'{RAW_DIR}/**/{folder}', recursive=True)
                if os.path.isdir(p) and glob.glob(p + '/*.graphml') and 'Patched' not in p]
        if hits:
            found[folder] = sorted(hits, key=len)[0]
    return found

def download_zip():
    meta = json.load(urllib.request.urlopen(f'https://zenodo.org/api/records/{ZENODO_RECORD}', timeout=60))
    zips = [f for f in meta.get('files', []) if f['key'].lower().endswith('.zip')]
    assert zips, 'No zip file in the Zenodo record'
    f = max(zips, key=lambda x: x['size'])
    url = f['links'].get('self') or f['links'].get('content')
    zdir = DATA / 'zip'; zdir.mkdir(parents=True, exist_ok=True)
    zp = zdir / f['key']
    log(f"downloading {f['key']} ({f['size']/1e9:.1f} GB) with 16 connections")
    t = time.time()
    if not (zp.exists() and zp.stat().st_size == f['size'] and not Path(str(zp) + '.aria2').exists()):
        if shutil.which('aria2c') is None:
            subprocess.run('apt-get -qq update && apt-get -qq install -y aria2', shell=True)
        subprocess.run(['aria2c', '-x16', '-s16', '-k4M', '--continue=true', '--file-allocation=none',
                        '--max-tries=0', '--retry-wait=5', '--timeout=60', '--summary-interval=60',
                        '--console-log-level=warn', '-d', str(zdir), '-o', f['key'], url], check=True)
    log(f'download: {(time.time()-t)/60:.1f} min')
    algo, _, want = f.get('checksum', ':').partition(':')
    if want:
        h = hashlib.new(algo)
        with open(zp, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b''):
                h.update(chunk)
        if h.hexdigest() != want:
            zp.unlink()
            sys.exit('Checksum mismatch: the zip was deleted, run again to download it again')
        log('checksum OK')
    return zp

def stage_prep(a):
    if (YOLO_DIR / 'tiles.jsonl').exists():
        log('tiles already prepared:', YOLO_DIR); return
    tar = IMPORT / 'pnid_tiles.tar'
    if tar.exists():                                       # tiles from the Kaggle output: no download needed
        log('extracting tiles from', tar)
        DATA.mkdir(parents=True, exist_ok=True)
        subprocess.run(['tar', '-xf', str(tar), '-C', str(DATA)], check=True)   # archive root is yolo/
        assert (YOLO_DIR / 'tiles.jsonl').exists(), 'tiles.jsonl not in the archive'
        return
    done_mark = RAW_DIR / '.unzip_done'                   # an interrupted unzip is redone, never trusted
    if not done_mark.exists() and len(find_dirs()) == 3 and not list((DATA / 'zip').glob('*.zip')):
        done_mark.touch()                                 # an earlier version finished the unzip and deleted the zip
    if not done_mark.exists():
        zp = download_zip()                               # aria2 continues a partial download
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(['unzip', '-q', '-o', str(zp), '*Complete/*', '-d', str(RAW_DIR)])
        if len(find_dirs()) < 3:
            log('Complete/ not found with the pattern, extracting the whole zip')
            subprocess.run(['unzip', '-q', '-o', str(zp), '-d', str(RAW_DIR)])
        assert len(find_dirs()) == 3, f'Could not find all three subsets: {find_dirs()}'
        done_mark.touch()
        zp.unlink()                                       # free ~9 GB
    src_dirs = find_dirs()
    for k, v in src_dirs.items():
        log(f"{k:22s} {len(glob.glob(v + '/*.graphml')):4d} graphml  {v}")

    import pandas as pd
    from multiprocessing import Pool
    drawings, unknown = [], collections.Counter()
    for folder, src in SOURCES.items():
        for g in sorted(glob.glob(f'{src_dirs[folder]}/*.graphml')):
            stem = g[:-len('.graphml')]
            img = next((stem + e for e in ('.png', '.jpg', '.jpeg', '.PNG', '.JPG') if os.path.exists(stem + e)), None)
            if img is None:
                log('no image for', g); continue
            boxes, unk = parse_graphml(g); unknown.update(unk)
            drawings.append({'src': src, 'id': Path(g).stem, 'img': img, 'gml': g, 'n': len(boxes),
                             **{c: sum(b[0] == i for b in boxes) for i, c in enumerate(CLASSES)}})
    if unknown:
        log('labels skipped (not in the 7 classes):', dict(unknown))
    split = make_split(drawings, OPEN100_VAL, OPEN100_TEST)
    for d in drawings:
        d['split'] = split[(d['src'], d['id'])]
    df = pd.DataFrame(drawings)
    print(df.groupby(['src', 'split']).size().unstack(), flush=True)
    print(df.groupby('split')[CLASSES].sum(), flush=True)
    for s in ('train', 'val', 'test'):
        for k in ('images', 'labels'):
            os.makedirs(f'{YOLO_DIR}/{k}/{s}', exist_ok=True)
    jobs = [(d['img'], d['gml'], d['src'], d['id'], d['split'], str(YOLO_DIR), TILE, OVERLAP, MIN_VISIBLE, KEEP_EMPTY, SEED)
            for d in drawings]
    t, recs = time.time(), []
    with Pool(n_cpus()) as pool:
        for i, r in enumerate(pool.imap_unordered(tile_drawing, jobs, chunksize=2)):
            recs += r
            if (i + 1) % 100 == 0:
                log(f'{i+1}/{len(jobs)} drawings, {len(recs)} tiles, {time.time()-t:.0f}s')
    errs = [r for r in recs if 'error' in r]; assert not errs, errs[:5]
    df.to_json(YOLO_DIR / 'drawings.jsonl', orient='records', lines=True)
    pd.DataFrame(recs).to_json(YOLO_DIR / 'tiles.jsonl', orient='records', lines=True)   # written last = "prep done"
    log(f'{len(recs)} tiles in {(time.time()-t)/60:.1f} min')

def load_tiles():
    """Tile table with image paths pointed at this machine (an imported Kaggle archive holds /tmp/pnid/... paths)."""
    import pandas as pd
    tiles = pd.read_json(YOLO_DIR / 'tiles.jsonl', lines=True)
    tiles['img'] = tiles.img.str.replace(r'^.*/yolo/', f'{YOLO_DIR}/', regex=True)
    return tiles

def build_lists():
    import yaml
    tiles = load_tiles()
    print(tiles.groupby(['split', 'src']).size().unstack(), flush=True)
    rare = {CLASSES.index(c) for c in ('tank', 'pump', 'inlet/outlet')}
    train_list = []
    for r in tiles[tiles.split == 'train'].itertuples():
        rep = OPEN100_REPEAT if r.src == 'open' else (RARE_REPEAT if rare & set(r.classes) else 1)
        train_list += [r.img] * rep
    random.Random(SEED).shuffle(train_list)
    lists = {'train': train_list, 'val': tiles[tiles.split == 'val'].img.tolist(),
             'test': tiles[tiles.split == 'test'].img.tolist()}
    for k, v in lists.items():
        Path(f'{YOLO_DIR}/{k}.txt').write_text('\n'.join(v) + '\n')
    assert os.path.exists(train_list[0]), f'tile image missing: {train_list[0]}'
    data_yaml = YOLO_DIR / 'pid2graph.yaml'
    yaml.safe_dump({'path': str(YOLO_DIR), 'train': f'{YOLO_DIR}/train.txt', 'val': f'{YOLO_DIR}/val.txt',
                    'test': f'{YOLO_DIR}/test.txt', 'names': {i: c for i, c in enumerate(CLASSES)}},
                   open(data_yaml, 'w'), sort_keys=False)
    log({k: len(v) for k, v in lists.items()}, 'images per split (train incl. repeats)')
    return str(data_yaml)

# ---------------- training ----------------
def run_order(p):   # base run = 0, ..._cont1 = 1, ...
    n = Path(p).parents[1].name
    return int(n.rsplit('_cont', 1)[1]) if '_cont' in n else 0

def latest_run(a):
    hits = sorted(RUNS.glob(f'{a.run_name}*/weights/last.pt'), key=run_order)
    return hits[-1].parents[1] if hits else RUNS / a.run_name

def import_checkpoint(a, run_dir):
    """Seed run_dir with a last.pt from another machine (the Kaggle run)."""
    src = Path(a.resume_from) if a.resume_from else IMPORT / 'last.pt'
    if not src.exists():
        if a.resume_from:
            sys.exit(f'--resume-from {src} not found')
        return False
    st, ep = ckpt_state(src)
    assert st in ('partial', 'finished'), f'{src} is not a usable checkpoint: {st} {ep}'
    w = run_dir / 'weights'; w.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, w / 'last.pt'); shutil.copy2(src, w / 'last_good.pt')
    csv = src.with_name('results.csv')
    if csv.exists() and not (run_dir / 'results.csv').exists():
        shutil.copy2(csv, run_dir / 'results.csv')        # keeps the Kaggle epochs in the curves
    log(f'imported {src} -> {w/"last.pt"}: {st}, ' + (f'{ep+1} epochs done' if st == 'partial' else 'run had finished'))
    return True

def set_total_epochs(w, epochs, done):
    """--epochs N on a partial run: change its planned total (LR schedule follows the new total)."""
    if not epochs:
        return
    import torch
    ck = torch.load(w / 'last.pt', map_location='cpu', weights_only=False)
    old = ck['train_args'].get('epochs')
    if old == epochs:
        return
    assert epochs > done + 1, f'--epochs {epochs} but {done + 1} epochs are already done'
    for f in ('last.pt', 'last_good.pt'):
        if (w / f).exists():
            c = ck if f == 'last.pt' else torch.load(w / f, map_location='cpu', weights_only=False)
            c['train_args']['epochs'] = epochs
            torch.save(c, w / (f + '.tmp')); os.replace(w / (f + '.tmp'), w / f)
    log(f'total epochs changed {old} -> {epochs}')

def stage_train(a, data_yaml):
    run_dir = RUNS / a.run_name
    if STOP_FILE.exists():
        STOP_FILE.unlink(); log('removed an old STOP file')
    w = run_dir / 'weights'
    state, ep = ckpt_state(w / 'last.pt')
    if state == 'corrupt' and (w / 'last_good.pt').exists():   # cut off while writing: use the last complete one
        shutil.copy2(w / 'last_good.pt', w / 'last.pt'); state, ep = ckpt_state(w / 'last.pt')
    assert state != 'corrupt', f'{w}/last.pt is unreadable'
    if state == 'missing' and import_checkpoint(a, run_dir):
        state, ep = ckpt_state(w / 'last.pt')
    log('run', a.run_name, 'state:', state, ep)

    device = a.device if a.device else ('0' if __import__('torch').cuda.is_available() else 'cpu')
    common = dict(data=data_yaml, batch=a.batch, device=device, workers=a.workers)
    extra = {'val_workers': a.val_workers, 'val_batch': a.val_batch}
    train_args = dict(
        **common, imgsz=a.imgsz, project=str(RUNS), exist_ok=True, patience=PATIENCE, seed=SEED, cache=False,
        amp=True, plots=True, hsv_h=0.0, hsv_s=0.0, hsv_v=0.2, degrees=0.0, translate=0.1, scale=0.25,
        fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=10, mixup=0.0)
    if state == 'partial':
        set_total_epochs(w, a.epochs, ep)
        log(f'resuming {run_dir.name} after epoch {ep + 1}')
        cfg = {'resume': str(w / 'last.pt'), 'overrides': {**common, 'save_dir': str(run_dir)}}
    elif state == 'finished':
        if a.extra_epochs <= 0:
            log(f'{run_dir.name} has finished and --extra-epochs is 0: no training')
            return latest_run(a), 'finished'
        # continue from the latest finished run as a new run with a fresh LR schedule
        k = 1
        while ckpt_state(RUNS / f'{a.run_name}_cont{k}' / 'weights' / 'last.pt')[0] == 'finished':
            k += 1
        run_dir = RUNS / f'{a.run_name}_cont{k}'
        if ckpt_state(run_dir / 'weights' / 'last.pt')[0] == 'partial':
            cfg = {'resume': str(run_dir / 'weights' / 'last.pt'), 'overrides': {**common, 'save_dir': str(run_dir)}}
        else:
            prev = sorted(RUNS.glob(f'{a.run_name}*/weights/last.pt'), key=run_order)
            prev = [p for p in prev if ckpt_state(p)[0] == 'finished'][-1]
            cfg = {'weights': str(prev), 'args': {**train_args, 'epochs': a.extra_epochs, 'name': run_dir.name,
                                                  'warmup_epochs': 1}}
        log('continuing training as', run_dir.name)
    else:
        cfg = {'weights': a.model, 'args': {**train_args, 'epochs': a.epochs or DEFAULT_EPOCHS, 'name': a.run_name}}

    run_dir.mkdir(parents=True, exist_ok=True)
    batches = [a.batch] + [b for b in (32, 24, 16, 12, 8) if b < a.batch][:3]
    bi, crashes = 0, 0
    while True:
        b = batches[bi]
        if 'args' in cfg: cfg['args']['batch'] = b
        else: cfg['overrides']['batch'] = b
        cfg.update(extra)
        log(f'training {run_dir.name} | batch {b} | workers {a.workers} | val batch {a.val_batch} / workers {a.val_workers} '
            f'| device {device} | RAM limit {ram_gb():.0f} GB')
        reason = run_guarded(cfg, run_dir, LOGS, STOP_FILE)
        if reason == 'finished' or reason.startswith('STOP') or reason == 'Ctrl-C':
            break
        if reason == 'out of GPU memory':
            if bi == len(batches) - 1:
                break
            bi += 1; log(f'out of GPU memory at batch {b}: retrying with batch {batches[bi]}')
        else:                                              # crash or kill (e.g. RAM): resume automatically
            crashes += 1
            if crashes > a.max_restarts:
                log(f'gave up after {a.max_restarts} automatic restarts'); break
            a.workers = max(2, a.workers // 2); common['workers'] = a.workers
            a.val_workers = max(1, a.val_workers // 2); extra['val_workers'] = a.val_workers
            log(f'automatic restart {crashes}/{a.max_restarts} in 30 s with fewer workers ({a.workers} train, {a.val_workers} val)')
            time.sleep(30)
        st = ckpt_state(run_dir / 'weights' / 'last.pt')[0]
        if st == 'partial':                                # resume from the last saved epoch
            cfg = {'resume': str(run_dir / 'weights' / 'last.pt'), 'overrides': {**common, 'save_dir': str(run_dir)}}
        elif 'args' in cfg:
            cfg['args'].update(common)
    log('last.pt state:', ckpt_state(run_dir / 'weights' / 'last.pt'))
    return run_dir, reason

# ---------------- evaluation ----------------
def stage_eval(a, run_dir, data_yaml):
    import numpy as np, pandas as pd, cv2, torch
    from ultralytics import YOLO
    wdir = run_dir / 'weights'
    pt = wdir / 'best.pt' if (wdir / 'best.pt').exists() else wdir / 'last.pt'
    if not pt.exists():
        log('no checkpoint to evaluate in', run_dir); return
    model = YOLO(str(pt)); dev = 0 if torch.cuda.is_available() else 'cpu'
    m = model.val(data=data_yaml, split='test', imgsz=a.imgsz, batch=16, device=dev, workers=a.workers, plots=True,
                  project=str(run_dir), name='test_tiles', exist_ok=True)
    log(f'{pt.name}  TEST tiles  mAP50 {m.box.map50:.3f}  mAP50-95 {m.box.map:.3f}')
    tbl = pd.DataFrame({'class': [CLASSES[i] for i in m.box.ap_class_index], 'mAP50': m.box.ap50,
                        'mAP50-95': m.box.ap}).round(3)
    tbl.to_csv(run_dir / 'test_tiles_per_class.csv', index=False); print(tbl.to_string(index=False), flush=True)

    drw = pd.read_json(YOLO_DIR / 'drawings.jsonl', lines=True, dtype={'id': str})
    test_drw = drw[drw.split == 'test']
    if not all(os.path.exists(p) for p in test_drw.img):
        log('whole-sheet test skipped: original drawings are not on this volume (tiles came from an archive)'); return
    tot = {s: collections.defaultdict(lambda: [0, 0, 0]) for s in ('dpid', 'syn', 'open', 'all')}
    for i, r in enumerate(test_drw.itertuples()):
        img = cv2.imread(r.img, cv2.IMREAD_GRAYSCALE)
        gt, _ = parse_graphml(r.gml)
        pb, ps, pc = predict_sheet(model, img, TILE, OVERLAP, conf=a.conf)
        for c, v in score_sheet(pb, ps, pc, gt).items():
            for key in (r.src, 'all'):
                tot[key][c] = [x + y for x, y in zip(tot[key][c], v)]
        if (i + 1) % 20 == 0:
            log(f'whole-sheet test {i+1}/{len(test_drw)}')
    rows = []
    for s, d in tot.items():
        for c in range(len(CLASSES)):
            tp, fp, fn = d[c]
            if tp + fp + fn == 0:
                continue
            p, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            rows.append({'source': s, 'class': CLASSES[c], 'GT': tp + fn, 'TP': tp, 'FP': fp, 'FN': fn,
                         'precision': round(p, 3), 'recall': round(rc, 3), 'F1': round(2*p*rc/max(p+rc, 1e-9), 3)})
    sheet = pd.DataFrame(rows); sheet.to_csv(run_dir / 'test_whole_sheets.csv', index=False)
    print(sheet.to_string(index=False), flush=True)
    import matplotlib.pyplot as plt
    colors = plt.cm.tab10.colors
    op = test_drw[test_drw.src == 'open']
    if len(op):
        r = op.iloc[0]
        img = cv2.imread(r.img, cv2.IMREAD_GRAYSCALE)
        pb, ps, pc = predict_sheet(model, img, TILE, OVERLAP, conf=a.conf)
        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        for (x0, y0, x1, y1), s_, c in zip(pb.astype(int), ps, pc):
            col = tuple(int(255 * v) for v in colors[int(c)][::-1])
            cv2.rectangle(vis, (x0, y0), (x1, y1), col, 2)
            cv2.putText(vis, f'{CLASSES[c]} {s_:.2f}', (x0, max(y0 - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
        cv2.imwrite(str(run_dir / f'pred_open100_{r.id}.png'), vis)
    log('evaluation written to', run_dir)

# ---------------- main ----------------
def main():
    ncpu = n_cpus()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stage', default='all', choices=['all', 'check', 'prep', 'eval'],
                   help='all = check + prep + train + eval')
    p.add_argument('--epochs', type=int, default=None, help=f'total epochs (default {DEFAULT_EPOCHS} for a new run). '
                   'Given on an unfinished run, it changes that run\'s total and resumes')
    p.add_argument('--extra-epochs', type=int, default=0, help='if the run has FINISHED: train this many more as _contN')
    p.add_argument('--batch', type=int, default=0, help='0 = from GPU memory (~1 image per GB at 1024 px: 24 GB -> 24, '
                   '48 GB -> 48). Out of memory -> smaller batch automatically')
    p.add_argument('--imgsz', type=int, default=1024)
    p.add_argument('--workers', type=int, default=0, help='train dataloader workers (0 = from RAM and CPUs, max 8)')
    p.add_argument('--val-workers', type=int, default=4, help='validation dataloader workers')
    p.add_argument('--val-batch', type=int, default=32, help='validation batch (Ultralytics default would be 2x batch)')
    p.add_argument('--model', default='yolo26s.pt')
    p.add_argument('--run-name', default='yolo26s_1024_ov25')
    p.add_argument('--resume-from', default='', help='a last.pt from another machine (default: import/last.pt if present)')
    p.add_argument('--device', default='', help="default '0' (first GPU)")
    p.add_argument('--conf', type=float, default=0.25, help='confidence for the whole-sheet test')
    p.add_argument('--no-eval', action='store_true')
    p.add_argument('--max-restarts', type=int, default=5, help='automatic resumes after a crash / kill')
    a = p.parse_args()
    if a.batch <= 0:
        a.batch = auto_batch()
    if a.workers <= 0:
        a.workers = auto_workers(a.batch)

    for d in (DATA, RUNS, IMPORT, LOGS):
        d.mkdir(parents=True, exist_ok=True)
    lock = open(ROOT / '.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit('Another pnid_runpod.py is already running on this volume (see logs/run.log)')
    os.chdir(ROOT)                                        # Ultralytics downloads yolo26s.pt etc. here
    log(f'===== pnid_runpod.py stage={a.stage} root={ROOT} args={vars(a)}')

    stage_check(a)
    if a.stage == 'check':
        return
    stage_prep(a)
    if a.stage == 'prep':
        return
    data_yaml = build_lists()
    if a.stage == 'eval':
        stage_eval(a, latest_run(a), data_yaml); return
    run_dir, reason = stage_train(a, data_yaml)
    if reason == 'finished' and not a.no_eval:
        stage_eval(a, run_dir, data_yaml)
    elif reason != 'finished':
        log(f'training stopped ({reason}); run the same command again to resume. Eval skipped.')
    log(f'===== done in {(time.time()-T0)/3600:.2f} h')

if __name__ == '__main__':
    main()
