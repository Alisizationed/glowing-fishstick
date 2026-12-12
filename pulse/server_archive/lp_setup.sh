set -x
export TMPDIR=/tmp PIP_CACHE_DIR=/tmp/pipcache_anastasia_danu
[ -d /home/anastasia_danu/LivePortrait ] || git clone --depth 1 https://github.com/KwaiVGI/LivePortrait.git /home/anastasia_danu/LivePortrait
[ -d /home/anastasia_danu/lpvenv ] || python3 -m venv /home/anastasia_danu/lpvenv
SP=$(/home/anastasia_danu/lpvenv/bin/python -c 'import site;print(site.getsitepackages()[0])')
echo "/mnt/nas500/anastasia_danu_pulse/genvenv/lib/python3.11/site-packages" > "$SP/genvenv_fallback.pth"
/home/anastasia_danu/lpvenv/bin/python -m pip install -q tyro rich pykalman onnx onnxruntime huggingface_hub
/home/anastasia_danu/lpvenv/bin/python -c "import numpy,torch,cv2,onnxruntime,tyro,pykalman;print('np',numpy.__version__,'torch',torch.__version__,torch.cuda.get_device_name(0),'cv2',cv2.__version__,'ort',onnxruntime.__version__)"
/home/anastasia_danu/lpvenv/bin/python -c "from huggingface_hub import snapshot_download as s; s('KwaiVGI/LivePortrait', local_dir='/home/anastasia_danu/LivePortrait/pretrained_weights', allow_patterns=['liveportrait/*','insightface/*'])"
du -sh /home/anastasia_danu/LivePortrait/pretrained_weights
cd /home/anastasia_danu/LivePortrait
/home/anastasia_danu/lpvenv/bin/python inference.py -s assets/examples/source/s0.jpg -d assets/examples/driving/d0.mp4 -o /mnt/nas500/anastasia_danu_pulse/lp_out/smoke
echo LP_EXIT=$?
ls -la /mnt/nas500/anastasia_danu_pulse/lp_out/smoke
