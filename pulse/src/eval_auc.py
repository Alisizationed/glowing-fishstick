#!/usr/bin/env python3
"""M3 - honest deepfake-detection AUC from the coherence features.

Logistic regression on the pulse-coherence features, scored with:
  * leave-one-subject-out (subject-disjoint: no identity leakage)
  * cross-generator: train on {real + generator A}, test on {held-out real +
    generator B}, and the reverse -> the "unseen generator" number
  * the chrominance / provenance control (supra-cardiac band): if it scores as
    well, the detector isn't really using pulse

Modes:
  python eval_auc.py                 original POS run -> auc_deepfake.md
  python eval_auc.py --compare       POS vs neural-reference vs combined on the
                                     SAME windows (features_neural*.csv)
                                     -> auc_deepfake_neural.md
  python eval_auc.py --save-final    fit the combined model on all data, pick the
                                     operating point from out-of-fold scores
                                     -> detector_neural.joblib
"""
import argparse, json, os, sys

W = "/mnt/nas500/anastasia_danu_pulse"
sys.path.insert(0, W)
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, roc_curve
from features_core import POS_FEATS, REF_FEATS, NEURAL_FEATS

OUT = f"{W}/fakes_out"
FEATS = POS_FEATS
COMBOS = [("wav2lip", "fomm"), ("fomm", "wav2lip"), ("wav2lip", "wav2lip"), ("fomm", "fomm")]


def make_clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=1000, class_weight="balanced"))


def _clean(df, feats):
    return df.replace([np.inf, -np.inf], np.nan).dropna(subset=feats)


def loso_scores(df, gen_train, gen_test, feats):
    """Out-of-fold window scores: train real+gen_train on other subjects,
    score held-out subject's real+gen_test."""
    df = _clean(df, feats)
    parts = []
    for subj in sorted(df.subject.unique()):
        tr = df[(df.subject != subj) & ((df.label == "real") | (df.generator == gen_train))]
        te = df[(df.subject == subj) & ((df.label == "real") | (df.generator == gen_test))]
        if te.empty or tr.empty or tr.label.nunique() < 2:
            continue
        clf = make_clf().fit(tr[feats].values, (tr.label == "fake").astype(int).values)
        te = te.copy()
        te["p"] = clf.predict_proba(te[feats].values)[:, 1]
        parts.append(te)
    return pd.concat(parts) if parts else pd.DataFrame()


def auc_of(y, s):
    y = np.asarray(y)
    return (roc_auc_score(y, s) if len(np.unique(y)) == 2 else float("nan")), len(y)


def win_auc(df, gt, ge, feats):
    sc = loso_scores(df, gt, ge, feats)
    if sc.empty:
        return float("nan"), 0
    return auc_of((sc.label == "fake").astype(int), sc.p)


def clip_auc(df, gt, ge, feats):
    sc = loso_scores(df, gt, ge, feats)
    if sc.empty:
        return float("nan"), 0
    g = sc.groupby(["subject", "generator"]).agg(p=("p", "mean"), lab=("label", "first")).reset_index()
    return auc_of((g.lab == "fake").astype(int), g.p)


def sanity(df, cols):
    agg = {"n": (cols[0], "size")}
    agg.update({c: (c, "median") for c in cols})
    return df.groupby(["label", "generator"]).agg(**agg).round(3)


def original(args):
    df = pd.read_csv(f"{OUT}/features.csv")
    lines = ["# Deepfake detection by pulse coherence - honest AUC\n",
             f"Features: {', '.join(FEATS)}. Classifier: logistic regression "
             "(standardized, balanced). Splits: leave-one-subject-out "
             "(subject-disjoint) and cross-generator.\n",
             "## Sanity gate - median features by class\n"]
    s = sanity(df, ["mean_corr", "hr_std", "snr_mean"])
    lines.append("```\n" + s.to_string() + "\n```\n"); print(s.to_string())
    for name, fn in (("window-level, leave-one-subject-out", win_auc), ("clip-level", clip_auc)):
        lines += [f"\n## AUC ({name})\n", "| train gen | test gen | AUC | n |\n|---|---|---|---|"]
        for gt, ge in COMBOS:
            auc, n = fn(df, gt, ge, FEATS)
            lines.append(f"| {gt} | {ge}{' (cross-gen)' if gt != ge else ''} | {auc:.3f} | {n} |")
            print(f"{name} train={gt} test={ge}: {auc:.3f} (n={n})")
    cpath = f"{OUT}/features_control.csv"
    if os.path.exists(cpath):
        dfc = pd.read_csv(cpath)
        lines += ["\n## Provenance control (supra-cardiac 3.5-6 Hz band)\n",
                  "| train gen | test gen | control AUC | n |\n|---|---|---|---|"]
        for gt, ge in COMBOS:
            auc, n = win_auc(dfc, gt, ge, FEATS)
            lines.append(f"| {gt} | {ge}{' (cross-gen)' if gt != ge else ''} | {auc:.3f} | {n} |")
    dst = args.out or f"{W}/auc_deepfake.md"
    open(dst, "w").write("\n".join(lines) + "\n"); print("wrote", dst)


SETS = [("POS regions", POS_FEATS), ("Neural reference", REF_FEATS), ("Combined", NEURAL_FEATS)]


def compare(args):
    df = pd.read_csv(f"{OUT}/features_neural.csv")
    cpath = f"{OUT}/features_neural_control.csv"
    dfc = pd.read_csv(cpath) if os.path.exists(cpath) else None
    L = ["# Neural rPPG front-end vs POS - honest AUC\n",
         "Same windows for every row (features_neural.csv): POS region features, "
         "PhysNet whole-face reference features (PURE-pretrained, no UBFC "
         "training), and both combined. Logistic regression, leave-one-subject-out, "
         "cross-generator.\n",
         "## Sanity gate - medians by class\n"]
    s = sanity(df, ["mean_corr", "mean_ref_corr", "snr_ref"])
    L.append("```\n" + s.to_string() + "\n```\n"); print(s.to_string())
    for title, fn, data in (("Window-level AUC", win_auc, df), ("Clip-level AUC", clip_auc, df),
                            ("Provenance control (3.5-6 Hz), window-level", win_auc, dfc)):
        if data is None:
            continue
        L += [f"\n## {title}\n",
              "| train → test | " + " | ".join(n for n, _ in SETS) + " |",
              "|---|" + "---|" * len(SETS)]
        for gt, ge in COMBOS:
            cells = []
            for _, feats in SETS:
                auc, n = fn(data, gt, ge, feats)
                cells.append(f"{auc:.3f}")
            tag = " (cross-gen)" if gt != ge else ""
            L.append(f"| {gt} → {ge}{tag} | " + " | ".join(cells) + " |")
            print(title, gt, ge, cells)
    dst = args.out or f"{W}/auc_deepfake_neural.md"
    open(dst, "w").write("\n".join(L) + "\n"); print("wrote", dst)


MODELS = {
    # name: (feature csv, feature list, rPPG description, engine label for the UI)
    "pos": ("features.csv", POS_FEATS, "POS (training-free) + trained classifier", "GPU backend · trained POS"),
    "neural": ("features_neural.csv", NEURAL_FEATS, "PhysNet PURE_PhysNet_DiffNormalized", "GPU · PhysNet"),
}


def save_final(args):
    import joblib
    csv, feats, rppg, label = MODELS[args.model]
    df = _clean(pd.read_csv(f"{OUT}/{csv}"), feats)
    # operating point from pooled out-of-fold cross-generator window scores
    oof = pd.concat([loso_scores(df, "wav2lip", "fomm", feats),
                     loso_scores(df, "fomm", "wav2lip", feats)])
    y = (oof.label == "fake").astype(int).values
    fpr, tpr, thr = roc_curve(y, oof.p.values)
    j = int(np.argmax(tpr - fpr))
    op = float(np.clip(thr[j], 0.05, 0.95))
    clf = make_clf().fit(df[feats].values, (df.label == "fake").astype(int).values)
    meta = {"model": args.model, "feats": feats, "band": [0.7, 3.0], "win_sec": 10.0, "fps": 30.0,
            "rppg": rppg, "engine_label": label, "threshold": op,
            "oof_auc": float(roc_auc_score(y, oof.p.values)),
            "oof_tpr": float(tpr[j]), "oof_fpr": float(fpr[j]), "n_windows": int(len(df))}
    dst = args.save_final if isinstance(args.save_final, str) else f"{W}/server/detector_{args.model}.joblib"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    joblib.dump({"pipeline": clf, "meta": meta}, dst)
    print("saved", dst, json.dumps(meta, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--save-final", nargs="?", const=True, default=None)
    ap.add_argument("--model", choices=list(MODELS), default="pos")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.compare:
        compare(a)
    elif a.save_final:
        save_final(a)
    else:
        original(a)


if __name__ == "__main__":
    main()
