#!/usr/bin/env python3
"""Demo deepfakes of a SYNTHETIC face (StyleGAN, no real person) with LivePortrait.

  A "talking": driven by LivePortrait's bundled talking-head clips, joined to ~30 s
  B "calm":    driven by a 30 s UBFC real clip (webcam-style framing)

Outputs iPhone-friendly H.264 (yuv420p, 720 px, 30 fps) to lp_out/demo/.

Usage (server, lpvenv): python make_selffake.py <source_image>
"""
import glob, json, os, subprocess, sys

W = "/mnt/nas500/anastasia_danu_pulse"
# LivePortrait + its venv live on the server's local disk (NAS small-file writes were too slow)
G = os.path.expanduser("~/LivePortrait")
PY = os.path.expanduser("~/lpvenv/bin/python")
OUT = f"{W}/lp_out/demo"
TMP = f"{W}/lp_out/tmp"
DRV = f"{G}/assets/examples/driving"


def sh(cmd):
    print("+", " ".join(cmd)[:200], flush=True)
    subprocess.run(cmd, check=True)


def duration(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "json", p], capture_output=True, text=True)
    try:
        return float(json.loads(r.stdout)["format"]["duration"])
    except Exception:
        return 0.0


def build_talking_driver(dst, target=30.0):
    clips, total = [], 0.0
    for p in sorted(glob.glob(f"{DRV}/d*.mp4"), key=lambda s: int(os.path.basename(s)[1:-4])):
        d = duration(p)
        if d >= 2.0:
            clips.append(p); total += d
        if total >= target:
            break
    print(f"talking driver: {len(clips)} clips, {total:.1f}s", flush=True)
    inputs, filt = [], []
    for i, p in enumerate(clips):
        inputs += ["-i", p]
        filt.append(f"[{i}:v]scale=512:512:force_original_aspect_ratio=decrease,"
                    f"pad=512:512:(ow-iw)/2:(oh-ih)/2,fps=30,setsar=1[v{i}]")
    filt.append("".join(f"[v{i}]" for i in range(len(clips))) + f"concat=n={len(clips)}:v=1:a=0[out]")
    sh(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", ";".join(filt),
        "-map", "[out]", "-t", str(target), "-c:v", "libx264", "-pix_fmt", "yuv420p", dst])


def animate(src, drv, tag):
    out_dir = f"{TMP}/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    sh([PY, "inference.py", "-s", src, "-d", drv, "-o", out_dir, "--flag-crop-driving-video"])
    res = [p for p in glob.glob(f"{out_dir}/*.mp4") if not p.endswith("_concat.mp4")]
    if not res:
        raise SystemExit(f"no output for {tag}")
    final = f"{OUT}/synthetic_face_deepfake_{tag}.mp4"
    sh(["ffmpeg", "-y", "-loglevel", "error", "-i", res[0], "-vf",
        "scale=720:720:force_original_aspect_ratio=decrease,pad=ceil(iw/2)*2:ceil(ih/2)*2,fps=30",
        "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", final])
    print(f"DONE {tag}: {final} {duration(final):.1f}s {os.path.getsize(final)/1e6:.1f} MB", flush=True)


def main():
    src = os.path.abspath(sys.argv[1])
    os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
    os.chdir(G)
    talk = f"{TMP}/driver_talking.mp4"
    build_talking_driver(talk)
    animate(src, talk, "talking")
    animate(src, f"{W}/fakes_out/real/subject12.mp4", "calm")
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
