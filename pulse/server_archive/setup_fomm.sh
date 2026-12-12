#!/bin/bash
set -e
mkdir -p /mnt/nas500/anastasia_danu_pulse/gen && cd /mnt/nas500/anastasia_danu_pulse/gen
[ -d first-order-model ] || git clone --depth 1 https://github.com/AliaksandrSiarohin/first-order-model.git
/mnt/nas500/anastasia_danu_pulse/genvenv/bin/pip install -q "numpy<2" scipy imageio imageio-ffmpeg scikit-image pyyaml tqdm matplotlib
echo FOMM_DEPS_DONE
