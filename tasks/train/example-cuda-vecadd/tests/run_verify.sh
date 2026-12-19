#!/bin/bash
# Verifier entry point. Receives the agent's answer as $1 (path to vec_add.cu).
# Must print a reward on the last line: 1.0 (pass) or 0.0 (fail).
#
# TODO (you):
#   1. compile:  nvcc -O2 tests/verify.cu "$1" -o /tmp/verify
#   2. run /tmp/verify against random inputs vs a CPU reference
#   3. print "1.0" if ALL sizes pass, else "0.0"
echo "0.0"
