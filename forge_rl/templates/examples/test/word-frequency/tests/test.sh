#!/bin/bash
expected=$(tr 'A-Z' 'a-z' < /app/text.txt | grep -oE '[a-z]+' | sort | uniq -c | sort -k1,1nr -k2 | head -1 | awk '{print $2}')
got=$(tr -d '[:space:]' < /app/answer.txt 2>/dev/null)
if [ -n "$got" ] && [ "$got" = "$expected" ]; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi
