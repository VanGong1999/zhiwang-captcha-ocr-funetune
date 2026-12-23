#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p logs
if [ -f collector.pid ]; then
  oldpid=$(cat collector.pid 2>/dev/null || true)
  if [ -n "$oldpid" ] && kill -0 "$oldpid" 2>/dev/null; then
    echo "collector already running (pid $oldpid)"
    exit 0
  fi
fi
if [ "$#" -eq 0 ]; then
  set -- --skip blockpuzzle,tencent,charword --clickword-interval 6
fi
nohup node collect.mjs "$@" >> logs/collector.log 2>&1 &
child=$!
sleep 1
if kill -0 "$child" 2>/dev/null; then
  echo "started pid $child; logs: logs/collector.log"
else
  echo "failed to start; last log lines:"
  tail -n 20 logs/collector.log 2>/dev/null || true
  exit 1
fi
