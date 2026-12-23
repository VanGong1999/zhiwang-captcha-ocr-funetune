#!/bin/sh
set -u
cd "$(dirname "$0")"
if [ ! -f collector.pid ]; then
  echo "not running (no collector.pid)"
  exit 0
fi
pid=$(cat collector.pid 2>/dev/null || true)
if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
  rm -f collector.pid
  echo "not running (removed stale collector.pid)"
  exit 0
fi
kill -TERM "$pid" 2>/dev/null || true
i=0
while kill -0 "$pid" 2>/dev/null; do
  i=$((i + 1))
  if [ "$i" -ge 50 ]; then
    echo "pid $pid did not stop within 5s; forcing"
    kill -KILL "$pid" 2>/dev/null || true
    break
  fi
  sleep 0.1
done
rm -f collector.pid
echo "stopped pid $pid"
