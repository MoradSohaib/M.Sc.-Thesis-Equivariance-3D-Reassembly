#!/bin/sh
# Every 5 s: this memory cgroup's usage and each running job's largest RSS (MB), one line, to see which jobs need how
# much memory. usage: WORK=... sh memlog.sh > memlog.txt
H=${WORK:?set WORK to the campaign work folder}
M=/sys/fs/cgroup/memory$(grep ':memory:' /proc/self/cgroup | cut -d: -f3)
while true; do
  line="$(date +%H:%M:%S) cg=$(( $(cat $M/memory.usage_in_bytes 2>/dev/null || echo 0) / 1048576 ))"
  for f in $H/campaign/state/*.running; do
    [ -e "$f" ] || continue
    j=$(basename $f .running); pid=$(sed 's/pid //' $f)
    rss=$(ps -o rss= --ppid $pid 2>/dev/null | sort -n | tail -1)
    [ -z "$rss" ] && rss=$(ps -o rss= -p $pid 2>/dev/null)
    line="$line $j=$(( ${rss:-0} / 1024 ))"
  done
  echo "$line"
  sleep 5
done
