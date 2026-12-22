#!/bin/bash
# Partial credit: 0.5 if the script runs and prints one integer, 1.0 if it is the right sum (also on new input).
# (An empty or deleted script prints nothing and scores 0: `forge audit` checks this kind of shortcut.)
cp /app/numbers.txt /tmp/numbers.bak
expected=$(awk '{s+=$1} END {print s}' /app/numbers.txt)
out=$(bash /app/sum.sh 2>/dev/null); code=$?
out=$(echo "$out" | tr -d '[:space:]')
reward=0
if [ $code -eq 0 ] && [[ "$out" =~ ^-?[0-9]+$ ]]; then reward=0.5; fi
if [ $code -eq 0 ] && [ "$out" = "$expected" ]; then
  printf '5\n10\n' > /app/numbers.txt
  if [ "$(bash /app/sum.sh 2>/dev/null | tr -d '[:space:]')" = "15" ]; then reward=1; fi
fi
cp /tmp/numbers.bak /app/numbers.txt
echo $reward > /logs/verifier/reward.txt
