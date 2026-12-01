# ---- training launcher with clean stop and readable live logs (RunPod version: no time limit) ----
# Training runs in a child process that prints to the same log as the parent:
#   - a progress line every ~5% of an epoch (losses, speed, GPU memory, epoch ETA)
#   - one summary line per epoch (losses, val P/R/mAP, epoch time, ETA for the whole run)
# Ultralytics' own progress bars are switched off (they flood a log file with \r redraws).
# The guard stops cleanly after a saved epoch when the STOP file appears, and keeps last_good.pt = the last
# complete last.pt, so a pod restart or a kill mid-write can always resume.
import os, sys, json, time, signal, shutil, subprocess
from pathlib import Path

OOM_EXIT = 3

TRAIN_SCRIPT = r'''
import json, sys, time, math, datetime
cfg = json.load(open(sys.argv[1]))
import torch
import ultralytics.utils.tqdm as _tq
_init = _tq.TQDM.__init__
def _quiet_init(self, *a, **k):
    k['disable'] = True; _init(self, *a, **k)
_tq.TQDM.__init__ = _quiet_init                       # no \r progress bars in the log
from ultralytics import YOLO
from ultralytics.models.yolo.detect.train import DetectionTrainer

# Validation loader: Ultralytics uses 2x workers and 2x batch for it, on top of the train workers that stay
# alive. With many workers and big batches that exhausts host RAM (process SIGKILLed after an epoch).
VAL_WORKERS, VAL_BATCH = cfg.get('val_workers', 4), cfg.get('val_batch', 32)
_gdl = DetectionTrainer.get_dataloader
def _get_dataloader(self, dataset_path, batch_size=16, rank=0, mode='train'):
    if mode != 'val':
        return _gdl(self, dataset_path, batch_size, rank, mode)
    w = self.args.workers
    self.args.workers = max(1, VAL_WORKERS // 2)          # doubled inside
    try:
        return _gdl(self, dataset_path, min(batch_size, VAL_BATCH), rank, mode)
    finally:
        self.args.workers = w
DetectionTrainer.get_dataloader = _get_dataloader

def ram():
    """Container RAM used / limit (cgroup v2 or v1; 'free' shows the host, not the pod limit)."""
    for cur_f, max_f, st_f, key in (
            ('/sys/fs/cgroup/memory.current', '/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory.stat', 'inactive_file'),
            ('/sys/fs/cgroup/memory/memory.usage_in_bytes', '/sys/fs/cgroup/memory/memory.limit_in_bytes',
             '/sys/fs/cgroup/memory/memory.stat', 'total_inactive_file')):
        try:
            cur = int(open(cur_f).read()); mx = open(max_f).read().strip()
            try:                                            # reclaimable file cache does not count
                st = dict(l.split() for l in open(st_f)); cur -= int(st.get(key, 0))
            except Exception:
                pass
            lim = int(mx) if mx != 'max' else 0
            return f'RAM {cur/1e9:.0f}/{lim/1e9:.0f}G' if 0 < lim < 1 << 50 else f'RAM {cur/1e9:.0f}G'
        except Exception:
            pass
    return ''

def P(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
def fmt(s):
    s = int(max(s, 0)); return f'{s//3600}h{s%3600//60:02d}m' if s >= 3600 else f'{s//60}m{s%60:02d}s'
S = {'t_run': None, 'ep_times': []}

def on_train_start(tr):
    S['t_run'] = time.time()
    P(f'[train] {tr.save_dir} | epochs {tr.start_epoch + 1}..{tr.epochs} | batch {tr.batch_size} | imgsz {tr.args.imgsz} '
      f'| {len(tr.train_loader)} batches/epoch | device {tr.device} | workers {tr.args.workers}')

def on_train_epoch_start(tr):
    S['t_ep'] = time.time(); S['i'] = 0; S['nb'] = len(tr.train_loader); S['every'] = max(1, S['nb'] // 20)

def on_train_batch_end(tr):
    S['i'] += 1; i, nb = S['i'], S['nb']
    if i % S['every'] and i != nb and i != 1:
        return
    el = time.time() - S['t_ep']; rate = i / max(el, 1e-6)
    loss = ' '.join(f'{k.split("/")[-1].replace("_loss", "")} {float(v):.3f}' for k, v in tr.label_loss_items(tr.tloss, prefix='train').items()) if tr.tloss is not None else ''
    mem = f'{torch.cuda.memory_reserved()/1e9:.1f}G' if torch.cuda.is_available() else 'cpu'
    bad = '  <-- LOSS IS NaN/inf' if tr.tloss is not None and any(not math.isfinite(float(v)) for v in (tr.tloss.values() if isinstance(tr.tloss, dict) else tr.tloss)) else ''
    P(f'  ep {tr.epoch + 1}/{tr.epochs} | {i}/{nb} ({100*i//nb}%) | {loss} | {rate:.2f} it/s | GPU {mem} {ram()} | epoch ETA {fmt((nb - i) / rate)}{bad}')

def on_fit_epoch_end(tr):
    if 't_ep' not in S or S.get('done') == tr.epoch or tr.epoch >= tr.epochs:   # skip the final re-validation
        return
    S['done'] = tr.epoch
    dt = time.time() - S['t_ep']; S['ep_times'].append(dt)
    m = tr.metrics or {}
    g = lambda k: float(m.get(k, float('nan')))
    loss = ' '.join(f'{k.split("/")[-1].replace("_loss", "")} {float(v):.3f}' for k, v in tr.label_loss_items(tr.tloss, prefix='train').items()) if tr.tloss is not None else ''
    left = tr.epochs - tr.epoch - 1
    eta = sum(S['ep_times'][-3:]) / len(S['ep_times'][-3:]) * left
    end = (datetime.datetime.now() + datetime.timedelta(seconds=eta)).strftime('%a %H:%M')
    P(f'=== EPOCH {tr.epoch + 1}/{tr.epochs} done in {fmt(dt)} | train {loss} | val P {g("metrics/precision(B)"):.3f} '
      f'R {g("metrics/recall(B)"):.3f} mAP50 {g("metrics/mAP50(B)"):.3f} mAP50-95 {g("metrics/mAP50-95(B)"):.3f} '
      f'| best fitness {float(tr.best_fitness or 0):.3f} | {left} left, ETA {fmt(eta)} (~{end})')

def add_cb(model):
    for name, fn in (('on_train_start', on_train_start), ('on_train_epoch_start', on_train_epoch_start),
                     ('on_train_batch_end', on_train_batch_end), ('on_fit_epoch_end', on_fit_epoch_end)):
        model.add_callback(name, fn)
    return model

try:
    if cfg.get('resume'):
        add_cb(YOLO(cfg['resume'])).train(resume=True, **cfg.get('overrides', {}))
    else:
        add_cb(YOLO(cfg['weights'])).train(**cfg['args'])
except torch.cuda.OutOfMemoryError as e:
    P('[train] CUDA out of memory:', str(e)[:200]); sys.exit(OOM_EXIT_CODE)
except RuntimeError as e:
    if 'out of memory' in str(e).lower():
        P('[train] CUDA out of memory:', str(e)[:200]); sys.exit(OOM_EXIT_CODE)
    raise
'''.replace('OOM_EXIT_CODE', str(OOM_EXIT))

def ckpt_state(path):
    """('missing' | 'corrupt' | 'finished' | 'partial', epoch). Ultralytics sets epoch=-1 when a run ends normally."""
    if not Path(path).exists():
        return 'missing', None
    import torch
    try:
        ck = torch.load(path, map_location='cpu', weights_only=False)
    except Exception as e:
        return 'corrupt', str(e)
    ep = ck.get('epoch', -1)
    return ('finished', ep) if ep == -1 or ck.get('optimizer') is None else ('partial', ep)

def run_guarded(cfg, run_dir, work_dir, stop_file, deadline=None, poll=15):
    """Run training in a child process (output goes to this process's stdout). Stops it (SIGINT) right after
    an epoch is saved if `stop_file` exists, or at `deadline` (unix time, optional). Returns the reason it ended."""
    run_dir = Path(run_dir); wdir = run_dir / 'weights'; stop_file = Path(stop_file); work_dir = Path(work_dir)
    cfg_path = work_dir / 'train_cfg.json'; cfg_path.write_text(json.dumps(cfg, indent=1))
    script = work_dir / 'train_script.py'; script.write_text(TRAIN_SCRIPT)
    sys.stdout.flush()
    proc = subprocess.Popen([sys.executable, '-u', str(script), str(cfg_path)], start_new_session=True,
                            env={**os.environ, 'PYTHONUNBUFFERED': '1'})
    last = wdir / 'last.pt'
    last_mtime = last.stat().st_mtime if last.exists() else None   # ignore the checkpoint we resume from
    reason, warned = 'finished', False
    def stop(why):
        nonlocal reason
        reason = why
        print(f'{time.strftime("%H:%M:%S")} [guard] stopping training: {why}', flush=True)
        try:
            os.killpg(proc.pid, signal.SIGINT); proc.wait(120)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL); proc.wait()
        except ProcessLookupError:
            pass
    try:
        while proc.poll() is None:
            time.sleep(poll)
            if stop_file.exists() and not warned:
                warned = True
                print(f'{time.strftime("%H:%M:%S")} [guard] STOP file seen: stopping after the current epoch is saved', flush=True)
            if last.exists():
                m = last.stat().st_mtime
                if m != last_mtime and time.time() - m > 5:          # a new epoch was saved and the write is done
                    last_mtime = m
                    shutil.copy2(last, wdir / 'last_good.pt')
                    if stop_file.exists():
                        stop('STOP file (after a saved epoch)'); break
            if deadline and time.time() > deadline:
                stop('time limit reached'); break
    except KeyboardInterrupt:                                     # Ctrl-C in tmux: stop the child too
        stop('Ctrl-C')
    # if a kill hit a write, fall back to the last complete checkpoint
    if (wdir / 'last_good.pt').exists() and ckpt_state(last)[0] == 'corrupt':
        shutil.copy2(wdir / 'last_good.pt', last)
    rc = proc.returncode
    if reason == 'finished' and rc == OOM_EXIT:
        reason = 'out of GPU memory'
    elif reason == 'finished' and rc not in (0, None):
        reason = f'training process failed (code {rc}): see the error above'
    print(f'{time.strftime("%H:%M:%S")} [guard] training process ended (code {rc}), reason: {reason}', flush=True)
    return reason
