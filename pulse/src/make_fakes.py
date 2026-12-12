#!/usr/bin/env python3
"""M1 - generate the real/fake benchmark for Challenge #37 Phase 2.

For every UBFC subject produce, all 30 s / 30 fps:
  real/<subj>.mp4   trimmed real clip (forehead pulse intact)
  fakeA/<subj>.mp4  Wav2Lip lip-sync  -> only the mouth is regenerated,
                    forehead/cheek pulse PRESERVED (honest "hard" fake)
  fakeB/<subj>.mp4  FOMM reenactment  -> whole face regenerated,
                    pulse DESTROYED (the fake the detector should flag)

Same identity across the three clips of a subject -> enables subject-disjoint
splits. Runs on the GPU server (genvenv) via jhub_exec; orchestrates the two
generator CLIs + ffmpeg. Idempotent: skips a clip that already exists.

Usage (on server):
  python make_fakes.py [--subjects 3,4,5] [--dur 30] [--force]
"""
import argparse, json, os, subprocess, sys, glob
import cv2

W = "/mnt/nas500/anastasia_danu_pulse"
FOMM = f"{W}/gen/first-order-model"
WL = f"{W}/gen/Wav2Lip"
PY = f"{W}/genvenv/bin/python"
OUT = f"{W}/fakes_out"
DRIVER_SUBJ = "subject4"          # motion source for FOMM (identity irrelevant)
ENV = dict(os.environ, MPLBACKEND="Agg")


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, env=ENV, **kw)


def find_vid(subj):
    hits = glob.glob(f"{W}/vids/{subj}/**/vid.avi", recursive=True)
    return hits[0] if hits else None


def crop_face(frame, cascade, margin=0.6, size=256):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
    if len(faces) == 0:
        return None
    x, y, w, h = sorted(faces, key=lambda f: f[2] * f[3])[-1]
    cx, cy = x + w / 2, y + h / 2
    s = int(max(w, h) * (1 + margin))
    x0, y0 = max(0, int(cx - s / 2)), max(0, int(cy - s / 2))
    return cv2.resize(frame[y0:y0 + s, x0:x0 + s], (size, size))


def make_source_png(subj, cascade, dst):
    cap = cv2.VideoCapture(find_vid(subj))
    for _ in range(90):
        ok, fr = cap.read()
        if not ok:
            break
        c = crop_face(fr, cascade)
        if c is not None:
            cv2.imwrite(dst, c)
            cap.release()
            return True
    cap.release()
    return False


def make_driving(subj, cascade, dst, dur, fps):
    """256x256 face-cropped driving clip for FOMM."""
    cap = cv2.VideoCapture(find_vid(subj))
    vw = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (256, 256))
    last, n = None, 0
    while n < dur * fps:
        ok, fr = cap.read()
        if not ok:
            break
        c = crop_face(fr, cascade)
        if c is None:
            c = last
        if c is None:
            continue
        vw.write(c)
        last = c
        n += 1
    cap.release()
    vw.release()
    return n


def ffmpeg_real(src, dst, dur, fps, w=640):
    return sh(f'ffmpeg -y -loglevel error -i "{src}" -t {dur} -r {fps} '
             f'-vf scale={w}:-2 -an "{dst}"')


def wav2lip(face, audio, dst):
    cmd = (f'cd {WL} && {PY} inference.py --checkpoint_path checkpoints/wav2lip_gan.pth '
           f'--face "{face}" --audio "{audio}" --outfile "{dst}"')
    return sh(cmd)


def fomm(source, driving, dst):
    cmd = (f'cd {FOMM} && {PY} demo.py --config config/vox-256.yaml '
           f'--checkpoint vox-cpk.pth.tar --source_image "{source}" '
           f'--driving_video "{driving}" --result_video "{dst}" --relative --adapt_scale')
    return sh(cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="")
    ap.add_argument("--dur", type=int, default=30)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    for d in ("real", "fakeA", "fakeB", "aux"):
        os.makedirs(f"{OUT}/{d}", exist_ok=True)

    subs = json.load(open(f"{W}/kaggle_subjects.json"))
    if isinstance(subs, dict):
        subs = subs.get("subjects", list(subs))
    if a.subjects:
        want = set(a.subjects.split(","))
        subs = [s for s in subs if s.replace("subject", "") in want or s in want]

    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    # shared driving clip + speech track (once)
    driving = f"{OUT}/aux/driving{a.dur}.mp4"
    if a.force or not os.path.exists(driving):
        n = make_driving(DRIVER_SUBJ, cascade, driving, a.dur, a.fps)
        print(f"[aux] driving {n} frames -> {driving}", flush=True)
    speech = f"{OUT}/aux/speech{a.dur}.wav"
    if a.force or not os.path.exists(speech):
        sh(f'ffmpeg -y -loglevel error -i "{WL}/input_audio.wav" -t {a.dur} "{speech}"')
        print(f"[aux] speech -> {speech}", flush=True)

    manifest = []
    for subj in subs:
        if not find_vid(subj):
            print(f"[{subj}] NO VIDEO, skip", flush=True)
            continue
        print(f"=== {subj} ===", flush=True)

        real = f"{OUT}/real/{subj}.mp4"
        if a.force or not os.path.exists(real):
            r = ffmpeg_real(find_vid(subj), real, a.dur, a.fps)
            if r.returncode:
                print(f"[{subj}] real FAIL {r.stderr[-200:]}", flush=True)
        if os.path.exists(real):
            manifest.append(dict(path=real, subject=subj, label="real", generator="none"))

        fA = f"{OUT}/fakeA/{subj}.mp4"
        if a.force or not os.path.exists(fA):
            r = wav2lip(real, speech, fA)
            tail = (r.stdout + r.stderr)[-250:]
            print(f"[{subj}] wav2lip rc={r.returncode} {tail}", flush=True)
        if os.path.exists(fA):
            manifest.append(dict(path=fA, subject=subj, label="fake", generator="wav2lip"))

        src = f"{OUT}/aux/src_{subj}.png"
        if a.force or not os.path.exists(src):
            make_source_png(subj, cascade, src)
        fB = f"{OUT}/fakeB/{subj}.mp4"
        if os.path.exists(src) and (a.force or not os.path.exists(fB)):
            r = fomm(src, driving, fB)
            tail = (r.stdout + r.stderr)[-250:]
            print(f"[{subj}] fomm rc={r.returncode} {tail}", flush=True)
        if os.path.exists(fB):
            manifest.append(dict(path=fB, subject=subj, label="fake", generator="fomm"))

        json.dump(manifest, open(f"{OUT}/manifest.json", "w"), indent=1)

    print(f"\nDONE: {len(manifest)} clips, manifest at {OUT}/manifest.json", flush=True)
    for lab in ("real", "fake"):
        print(lab, sum(1 for m in manifest if m["label"] == lab))


if __name__ == "__main__":
    main()
