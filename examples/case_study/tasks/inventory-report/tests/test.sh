#!/bin/bash
# Five independent checks, 0.2 each; the expected values come from a reference implementation in this
# folder, run on inputs generated here (the agent never sees them).
cd /tests
python3 /tests/check.py > /logs/verifier/check.log 2>&1
cat /logs/verifier/check.log
