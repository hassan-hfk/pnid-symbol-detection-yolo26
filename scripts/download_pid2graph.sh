#!/usr/bin/env bash
# Download and extract PID2Graph (Zenodo record 14803338, CC BY-SA 4.0).
# 9.3 GB download, ~21 GB on disk including the zip.
#
# Fast version: splits the file into byte ranges and downloads them over
# several connections at once. Resumable: just re-run it if it stops.
# A half-finished PID2Graph.zip left by the old single-connection script is
# kept, and only the missing bytes are fetched.
#
#   scripts/download_pid2graph.sh                 # -> ~/Datasets/PID2Graph
#   scripts/download_pid2graph.sh /data/pid       # -> another folder
#   CONN=16 scripts/download_pid2graph.sh         # more connections
#
# If Zenodo starts answering 429 (too many requests), lower CONN.
# Uses aria2c if installed (sudo apt install aria2), otherwise parallel curl.
# Verifies the MD5 published by Zenodo before extracting.
set -euo pipefail

DEST="${1:-$HOME/Datasets/PID2Graph}"
CONN="${CONN:-8}"
MIN_SPLIT="${MIN_SPLIT:-20M}"   # aria2 piece size; only lower it for tests
RECORD=14803338
FILE=PID2Graph.zip
URL="${PID2GRAPH_URL:-https://zenodo.org/records/$RECORD/files/$FILE?download=1}"
API="https://zenodo.org/api/records/$RECORD"

mkdir -p "$DEST"
cd "$DEST"

if [ -d PID2Graph/Complete ]; then
  echo "Already extracted: $DEST/PID2Graph"
  exit 0
fi

# Never leave part downloads running behind the script; progress on disk is kept.
stop_parts() {
  local p
  for p in $(jobs -p); do
    kill -STOP "$p" 2>/dev/null || true   # freeze it so it can't start a new curl
    pkill -P "$p" 2>/dev/null || true     # stop its curl / sleep
    kill "$p" 2>/dev/null || true
    kill -CONT "$p" 2>/dev/null || true
  done
}
trap stop_parts EXIT
trap 'echo; echo "Stopped. Re-run to resume."; exit 130' INT TERM

# ---- free space check ----------------------------------------------------------
avail_gb=$(df -Pk . | awk 'NR==2 {print int($4/1024/1024)}')
if [ "$avail_gb" -lt 22 ]; then
  echo "WARNING: only ${avail_gb} GB free in $DEST; ~21 GB needed." >&2
fi

# ---- expected checksum from the Zenodo API (optional) -------------------------
EXPECTED_MD5=$(curl -fsSL --retry 3 --max-time 60 "$API" 2>/dev/null | python3 -c '
import json, sys
d = json.load(sys.stdin)
files = d.get("files") or []
if isinstance(files, dict):
    files = files.get("entries") or []
    files = files.values() if isinstance(files, dict) else files
for f in files:
    if f.get("key") == sys.argv[1]:
        print(f.get("checksum", "").split(":", 1)[-1]); break
' "$FILE" 2>/dev/null || true)

verify() {
  if [ -z "$EXPECTED_MD5" ]; then
    echo "No checksum from Zenodo API, skipping MD5 check (unzip -t still runs)."
    unzip -tq "$FILE" >/dev/null && echo "Zip test OK."
    return
  fi
  echo "Verifying MD5 ..."
  local got
  got=$(md5sum "$FILE" | awk '{print $1}')
  if [ "$got" != "$EXPECTED_MD5" ]; then
    echo "MD5 mismatch: got $got, expected $EXPECTED_MD5. Delete $FILE and re-run." >&2
    exit 1
  fi
  echo "MD5 OK."
}

filesize() { [ -f "$1" ] && stat -c%s "$1" || echo 0; }

# ---- downloader 1: aria2c ------------------------------------------------------
download_aria2() {
  aria2c \
    --continue=true \
    --max-connection-per-server="$CONN" --split="$CONN" --min-split-size="$MIN_SPLIT" \
    --file-allocation=none --auto-file-renaming=false --allow-overwrite=false \
    --max-tries=0 --retry-wait=10 --timeout=60 --connect-timeout=30 \
    --summary-interval=30 --console-log-level=warn \
    -o "$FILE" "$URL"
}

# ---- downloader 2: parallel curl range requests --------------------------------
# Bytes [0, BASE) are already in $FILE (from an earlier single-connection run).
# Bytes [BASE, SIZE) are split into CONN parts, fetched in parallel, then
# appended to $FILE in order. BASE is saved so a resumed run splits the same way.
fetch_part() {   # $1 part file, $2 first byte, $3 last byte
  local f="$1" want=$(( $3 - $2 + 1 )) have code
  while :; do
    # A .tmp left by an interrupted run is a valid prefix if its saved
    # headers say 206: keep those bytes instead of downloading them again.
    if [ -s "$f.tmp" ] && [ -f "$f.hdr" ]; then
      code=$(awk '/^HTTP\//{c=$2} END{print c}' "$f.hdr")
      [ "$code" = "206" ] && cat "$f.tmp" >> "$f"
    fi
    rm -f "$f.tmp" "$f.hdr"

    have=$(filesize "$f")
    if [ "$have" -ge "$want" ]; then
      [ "$have" -gt "$want" ] && truncate -s "$want" "$f"
      break
    fi
    code=$(curl -sSL --connect-timeout 30 --speed-time 60 --speed-limit 1024 \
             -D "$f.hdr" -r "$(( $2 + have ))-$3" -o "$f.tmp" -w '%{http_code}' \
             "$URL" 2>/dev/null || true)
    # Keep bytes only from a real partial response (206). A cut connection
    # still leaves a valid prefix, which the top of the loop appends.
    if [ "$code" != "206" ]; then
      rm -f "$f.tmp"
      [ "$code" = "429" ] && echo "  $f: HTTP 429 (rate limited), waiting" >&2
      sleep 15
    fi
  done
  rm -f "$f.tmp" "$f.hdr"
}

download_curl_parallel() {
  local size probe base part i start end n pids=()

  size=$(curl -sIL --retry 5 --max-time 60 "$URL" \
    | awk 'tolower($1)=="content-length:" {v=$2} END {gsub(/\r/,"",v); print v}')
  probe=$(curl -sL --retry 5 --max-time 60 -r 0-0 -o /dev/null -w '%{http_code}' "$URL" || true)

  if [ -z "$size" ] || [ "$probe" != "206" ]; then
    echo "Server did not accept range requests (HTTP $probe); using one connection." >&2
    curl -L -C - --retry 10 --retry-delay 5 -o "$FILE" "$URL"
    return
  fi

  if [ -f "$FILE.base" ]; then
    base=$(cat "$FILE.base")
  else
    base=$(filesize "$FILE")
    echo "$base" > "$FILE.base"
  fi
  if [ "$base" -ge "$size" ]; then
    rm -f "$FILE.base"; return
  fi

  n=$CONN
  part=$(( (size - base + n - 1) / n ))
  echo "Size: $((size / 1048576)) MB, already have $((base / 1048576)) MB, $n parts."

  for ((i = 0; i < n; i++)); do
    start=$(( base + i * part ))
    [ "$start" -ge "$size" ] && break
    end=$(( start + part - 1 ))
    [ "$end" -ge "$size" ] && end=$(( size - 1 ))
    fetch_part "$FILE.part$i" "$start" "$end" &
    pids+=($!)
  done

  # progress line while parts download
  local t0=$SECONDS got prev=0 rate
  while jobs -r | grep -q .; do
    got=$(( base + $( { stat -c%s "$FILE".part* 2>/dev/null || true; } \
                         | awk '{s+=$1} END {print s+0}') ))
    rate=$(( (got - prev) / 1024 / 5 ))
    [ "$prev" -eq 0 ] && rate=0
    prev=$got
    printf '\r  %d / %d MB  (%d%%, ~%d KB/s)   ' \
      "$((got / 1048576))" "$((size / 1048576))" "$((got * 100 / size))" "$rate"
    sleep 5
  done
  wait "${pids[@]}"
  echo

  echo "Joining parts ..."
  for ((i = 0; i < ${#pids[@]}; i++)); do
    cat "$FILE.part$i" >> "$FILE"
    rm -f "$FILE.part$i"
  done
  rm -f "$FILE.base"

  if [ "$(filesize "$FILE")" -ne "$size" ]; then
    echo "Size mismatch after join: $(filesize "$FILE") vs $size. Delete $FILE* and re-run." >&2
    exit 1
  fi
}

# ---- run -----------------------------------------------------------------------
echo "Downloading PID2Graph to $DEST with $CONN connections ..."
if command -v aria2c >/dev/null 2>&1 && ! ls "$FILE".part* >/dev/null 2>&1; then
  download_aria2
else
  echo "Using parallel curl (install aria2 for a faster, nicer download)."
  download_curl_parallel
fi

