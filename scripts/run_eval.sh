#!/bin/bash
set -e
CONFIG="${1:-config/default.yaml}"
python -m src.evaluate "$CONFIG"
