#!/bin/bash
expected=$(awk -F, 'NR > 1 && $2 == "north" {s += $3} END {printf "%.2f", s}' /app/sales.csv)
got=$(tr -d '[:space:]' < /app/total.txt 2>/dev/null)
if [ "$got" = "$expected" ]; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi
