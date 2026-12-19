#!/bin/bash
# The expected count is computed from the log itself, so the test stays correct if the log changes.
expected=$(awk '$2 == "ERROR"' /app/server.log | wc -l)
got=$(tr -d '[:space:]' < /app/answer.txt 2>/dev/null)
if [ "$got" = "$expected" ]; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi
