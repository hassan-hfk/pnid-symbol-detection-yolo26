#!/bin/bash
# Headless launcher for the RunPod pod (SSH only, no Jupyter needed).
# Installs what the pod is missing, then runs pnid_runpod.py inside tmux (session "pnid"), with all output
# also appended to /workspace/train.log. Safe to run again after a stop or a pod restart: it resumes.
#   bash /workspace/pnid/code/run.sh                      # 50 epochs (or resume the current run)
#   bash /workspace/pnid/code/run.sh --extra-epochs 50    # after a finished run: 50 more as a new run
#   tmux attach -t pnid      (detach: Ctrl-b then d)     tail -f /workspace/train.log
#   touch /workspace/pnid/STOP                            # clean stop after the current epoch is saved
set -e
CODE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${PNID_ROOT:-/workspace/pnid}"
LOG="${PNID_LOG:-/workspace/train.log}"
mkdir -p "$ROOT" "$(dirname "$LOG")"
if pgrep -f "pnid_runpod.py" >/dev/null; then
  echo "Already running. Watch it: tmux attach -t pnid   or   tail -f $LOG"; exit 0
fi

# 1) system packages (the container disk is reset on a pod restart, so this is checked every time)
need=""
command -v aria2c >/dev/null || need="$need aria2"
command -v unzip  >/dev/null || need="$need unzip"
command -v tmux   >/dev/null || need="$need tmux"
ldconfig -p | grep -q libGL.so.1 || need="$need libgl1 libglib2.0-0"
if [ -n "$need" ]; then echo "apt install:$need"; apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y $need >/dev/null; fi

# 2) torch: keep the image's build. Only a Blackwell GPU (RTX PRO / 50xx, sm_120) with torch < 2.7 gets the cu128 wheels.
#    A6000 / A5000 / 4090 etc. work with the image's torch as it is (e.g. 2.4 + CUDA 12.4).
if ! python -c "
import torch, sys
v = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2])
blackwell = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 12
sys.exit(1 if blackwell and v < (2, 7) else 0)"; then
  echo "Blackwell GPU with torch < 2.7: installing the CUDA 12.8 build"
  pip install -q -U torch torchvision --index-url https://download.pytorch.org/whl/cu128
fi

# 3) ultralytics, pinned to the torch that is installed so pip can never swap it
if ! python -c "import ultralytics, pandas, yaml, matplotlib" 2>/dev/null; then
  pip freeze | grep -iE '^(torch|torchvision|torchaudio)==' > /tmp/pnid_torch_pin.txt || true
  echo "pip install ultralytics==8.4.215 (torch pinned: $(tr '\n' ' ' < /tmp/pnid_torch_pin.txt))"
  pip install -q -c /tmp/pnid_torch_pin.txt ultralytics==8.4.215 pandas pyyaml matplotlib
fi
python -c "import torch, ultralytics; print('torch', torch.__version__, '| ultralytics', ultralytics.__version__)"

# 4) start: tmux if available (re-attach any time), else nohup. Output is unbuffered and tee'd to the log.
export PYTHONUNBUFFERED=1
CMD="cd '$ROOT' && python -u '$CODE/pnid_runpod.py' $* 2>&1 | tee -a '$LOG'"
if command -v tmux >/dev/null; then
  tmux kill-session -t pnid 2>/dev/null || true
  tmux new-session -d -s pnid -x 220 -y 50 "bash -c \"$CMD; echo; echo '[pnid_runpod.py ended - Enter closes this window]'; read\""
  tmux set-option -t pnid history-limit 50000 >/dev/null
  echo "Started in tmux session 'pnid'."
else
  setsid nohup bash -c "$CMD" >/dev/null 2>&1 < /dev/null &
  echo "Started with nohup (pid $!)."
fi
echo "Watch:  tail -f $LOG      or   tmux attach -t pnid   (detach: Ctrl-b d)"
echo "Stop :  touch $ROOT/STOP  (after the current epoch)    Resume: run this script again"
