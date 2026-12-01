#!/bin/bash
# Pod resource monitor (refreshes every 5 s, Ctrl-C to quit):  bash /workspace/pnid/code/mon.sh
# RAM is the container's own limit (cgroup), not the host's 503 GB that `free` shows.
while true; do
  clear; date
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv
  if [ -f /sys/fs/cgroup/memory/memory.limit_in_bytes ]; then m=/sys/fs/cgroup/memory
    used=$(( $(cat $m/memory.usage_in_bytes) - $(awk '$1=="total_inactive_file"{print $2}' $m/memory.stat) ))
    lim=$(cat $m/memory.limit_in_bytes); peak=$(cat $m/memory.max_usage_in_bytes); kills=$(awk '$1=="oom_kill"{print $2}' $m/memory.oom_control)
  else m=/sys/fs/cgroup
    used=$(( $(cat $m/memory.current) - $(awk '$1=="inactive_file"{print $2}' $m/memory.stat) ))
    lim=$(cat $m/memory.max); peak=$(cat $m/memory.peak 2>/dev/null || echo 0); kills=$(awk '$1=="oom_kill"{print $2}' $m/memory.events)
  fi
  G=1073741824
  echo "RAM used $((used/G)) GB / limit $((lim/G)) GB | peak $((peak/G)) GB (incl. file cache) | OOM kills so far: $kills"
  echo "CPU load: $(cut -d' ' -f1-3 /proc/loadavg) | vCPUs: $(nproc)"
  echo "Disk /workspace: $(df -h /workspace | awk 'NR==2{print $3" used / "$2}')"
  echo; tail -n 4 /workspace/train.log 2>/dev/null | cut -c1-200
  sleep 5
done
