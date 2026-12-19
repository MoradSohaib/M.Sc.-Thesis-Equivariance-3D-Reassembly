#!/bin/sh
# The campaign at a glance: jobs done, running (with progress) and failed. usage: WORK=... sh status.sh
H=${WORK:?set WORK to the campaign work folder}
cd $H/campaign/state
total=$(grep -c . $H/campaign/jobs.jsonl)
echo "$(date +%H:%M) jobs $total: done $(ls | grep -c '\.done$'), running $(ls | grep -c '\.running$'), failed $(ls | grep -c '\.failed$')"
for f in $(ls | grep '\.running$'); do j=${f%.running}; p=$(tr '\r' '\n' < $H/campaign/logs/$j.log | grep -oE '(\] +|^  )[0-9]+/[0-9]+' | tail -1 | grep -oE '[0-9]+/[0-9]+'); echo "  running $j $p"; done
for f in $(ls | grep '\.failed$'); do j=${f%.failed}; echo "  FAILED $j: $(tail -2 $H/campaign/logs/$j.log | tr '\n' ' ' | cut -c1-200)"; done
