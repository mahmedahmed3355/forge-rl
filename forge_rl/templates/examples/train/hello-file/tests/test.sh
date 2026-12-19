#!/bin/bash
# Reward 1 when /app/hello.txt holds exactly "Hello, World!".
if [ -f /app/hello.txt ] && [ "$(cat /app/hello.txt)" = "Hello, World!" ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
