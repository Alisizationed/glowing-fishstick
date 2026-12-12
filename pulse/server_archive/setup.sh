#!/bin/bash
set -e
cd /mnt/nas500/anastasia_danu_pulse
python3 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install numpy scipy opencv-python-headless gdown
echo SETUP_DONE
