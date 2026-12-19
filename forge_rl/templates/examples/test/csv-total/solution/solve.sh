#!/bin/bash
awk -F, 'NR > 1 && $2 == "north" {s += $3} END {printf "%.2f", s}' /app/sales.csv > /app/total.txt
