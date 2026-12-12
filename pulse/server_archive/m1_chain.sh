set -x
cd /mnt/nas500/anastasia_danu_pulse
/mnt/nas500/anastasia_danu_pulse/genvenv/bin/python extract_neural_bvp.py && /mnt/nas500/anastasia_danu_pulse/genvenv/bin/python coherence_features.py --bvp neural --band cardiac && /mnt/nas500/anastasia_danu_pulse/genvenv/bin/python coherence_features.py --bvp neural --band control && /mnt/nas500/anastasia_danu_pulse/genvenv/bin/python eval_auc.py --compare && /mnt/nas500/anastasia_danu_pulse/genvenv/bin/python eval_auc.py --save-final && /mnt/nas500/anastasia_danu_pulse/genvenv/bin/python hr_mae_neural.py
echo M1_EXIT=$?
