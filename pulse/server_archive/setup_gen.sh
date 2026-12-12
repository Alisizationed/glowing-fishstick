#!/bin/bash
set -e
cd /mnt/nas500/anastasia_danu_pulse
python3 -m venv genvenv
./genvenv/bin/pip install --upgrade pip -q
./genvenv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
echo GENVENV_TORCH_DONE
