#!/bin/bash
# Partial credit: 0.5 if the script runs, 1.0 if it also prints the right sum (also on new input).
cp /app/numbers.txt /tmp/numbers.bak
expected=$(awk '{s+=$1} END {print s}' /app/numbers.txt)
out=$(bash /app/sum.sh 2>/dev/null); code=$?
reward=0
if [ $code -eq 0 ]; then reward=0.5; fi
if [ $code -eq 0 ] && [ "$(echo "$out" | tr -d '[:space:]')" = "$expected" ]; then
  printf '5\n10\n' > /app/numbers.txt
  if [ "$(bash /app/sum.sh 2>/dev/null | tr -d '[:space:]')" = "15" ]; then reward=1; fi
fi
cp /tmp/numbers.bak /app/numbers.txt
echo $reward > /logs/verifier/reward.txt
