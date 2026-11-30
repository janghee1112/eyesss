#!/bin/zsh
cd -- "${0:A:h}" || exit 1
exec /opt/anaconda3/bin/python3 -B run_demo.py --open
