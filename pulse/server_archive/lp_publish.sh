D=/mnt/nas500/anastasia_danu_pulse/lp_out/demo; WEB=/mnt/nas500/anastasia_danu_pulse/server/web/demo
mkdir -p $WEB
for i in $(seq 1 240); do
  for t in talking calm; do
    f=$D/synthetic_face_deepfake_$t.mp4
    if [ -s $f ] && [ ! -e $WEB/$t.done ] && ! pgrep -f "deepfake_$t.mp4" >/dev/null; then
      cp $f $WEB/ && touch $WEB/$t.done && echo "published $t $(date)"
    fi
  done
  [ -e $WEB/talking.done ] && [ -e $WEB/calm.done ] && { echo ALL_PUBLISHED; exit 0; }
  sleep 15
done
echo WATCHER_TIMEOUT
