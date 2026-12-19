#!/bin/bash
total=0
while read n; do
  total=$((total + n)
done < /app/numbers.txt
echo "$total"
