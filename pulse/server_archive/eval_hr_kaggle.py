
import os, sys, json, time, glob, subprocess, zipfile, shutil
import numpy as np, cv2
from scipy import signal

W="/mnt/nas500/anastasia_danu_pulse"; DS="ashfakyeafi/ubfc-2"
N=int(sys.argv[1]) if len(sys.argv)>1 else 3
START=int(sys.argv[2]) if len(sys.argv)>2 else 0
subs=json.load(open(f"{W}/kaggle_subjects.json"))
subs=subs[START:START+N] if N>0 else subs
os.makedirs(f"{W}/cache",exist_ok=True); os.makedirs(f"{W}/data",exist_ok=True)
CASC=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
env=dict(os.environ); env.setdefault("KAGGLE_USERNAME","token")

def kag(fpath,outdir):
    os.makedirs(outdir,exist_ok=True)
    subprocess.run([f"{W}/venv/bin/kaggle","datasets","download",DS,"-f",fpath,"-p",outdir,"--force"],
                   env=env,check=True,capture_output=True,text=True,timeout=2400)
    for z in glob.glob(f"{outdir}/**/*.zip",recursive=True):
        with zipfile.ZipFile(z) as zz: zz.extractall(os.path.dirname(z))
        os.remove(z)

def find1(d,name):
    hits=glob.glob(f"{d}/**/{name}",recursive=True)
    if not hits: raise FileNotFoundError(f"{name} not in {d}")
    return hits[0]

def bandpass(x,fs,lo=0.7,hi=3.0,order=4):
    b,a=signal.butter(order,[lo/(fs/2),hi/(fs/2)],btype="band"); return signal.filtfilt(b,a,x)
def POS(RGB,fs):
    n=len(RGB);H=np.zeros(n);l=int(1.6*fs)
    for i in range(l-1,n):
        m=i-l+1;C=RGB[m:i+1];mu=C.mean(0);Cn=C/(mu+1e-9)
        S=np.array([[0,1,-1],[-2,1,1]])@Cn.T
        h=S[0]+(np.std(S[0])/(np.std(S[1])+1e-9))*S[1];H[m:i+1]+=(h-h.mean())
    return H
def CHROM(RGB,fs):
    Rn=RGB[:,0]/(RGB[:,0].mean()+1e-9);Gn=RGB[:,1]/(RGB[:,1].mean()+1e-9);Bn=RGB[:,2]/(RGB[:,2].mean()+1e-9)
    Xf=bandpass(3*Rn-2*Gn,fs);Yf=bandpass(1.5*Rn+Gn-1.5*Bn,fs)
    a=np.std(Xf)/(np.std(Yf)+1e-9);return Xf-a*Yf
def hr(x,fs,lo=0.7,hi=3.0):
    x=bandpass(x,fs,lo,hi);f,P=signal.periodogram(x,fs,window="hann",nfft=max(2048,len(x)))
    m=(f>=lo)&(f<=hi);return f[m][np.argmax(P[m])]*60
def extract(vid):
    cap=cv2.VideoCapture(vid);fps=cap.get(cv2.CAP_PROP_FPS) or 30.0
    tr=[];box=None;i=0
    while True:
        ok,fr=cap.read()
        if not ok:break
        if i%15==0 or box is None:
            g=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY)
            fc=CASC.detectMultiScale(g,1.2,5,minSize=(120,120))
            if len(fc):box=max(fc,key=lambda b:b[2]*b[3])
        if box is not None:
            x,y,w,h=box
            roi=fr[y+int(0.1*h):y+int(0.9*h), x+int(0.2*w):x+int(0.8*w)]
            if roi.size:tr.append([roi[:,:,2].mean(),roi[:,:,1].mean(),roi[:,:,0].mean()])
        i+=1
    cap.release();return np.array(tr,dtype=np.float64),fps

res=[]
for s in subs:
    t0=time.time(); d=f"{W}/data/{s}"; cache=f"{W}/cache/{s}.npz"
    try:
        if os.path.exists(cache):
            z=np.load(cache);RGB=z["rgb"];fps=float(z["fps"])
            gt_ref=float(z["ref"])
        else:
            kag(f"{s}/ground_truth.txt",d); gt=find1(d,"ground_truth.txt")
            arr=np.loadtxt(gt); gt_ref=float(np.mean(arr[1]))
            kag(f"{s}/vid.avi",d); vid=find1(d,"vid.avi")
            RGB,fps=extract(vid)
            np.savez_compressed(cache,rgb=RGB,fps=fps,ref=gt_ref)
            shutil.rmtree(d,ignore_errors=True)
        hp=hr(POS(RGB,fps),fps); hc=hr(CHROM(RGB,fps),fps)
        res.append({"s":s,"ref":gt_ref,"pos":hp,"chrom":hc,"frames":len(RGB),"sec":round(time.time()-t0,1)})
        print(f"{s}: ref={gt_ref:.1f} POS={hp:.1f} CHROM={hc:.1f} err_pos={hp-gt_ref:+.1f} frames={len(RGB)} ({res[-1]['sec']}s)",flush=True)
    except Exception as e:
        print(f"{s}: ERROR {type(e).__name__}: {str(e)[:120]}",flush=True)
        shutil.rmtree(d,ignore_errors=True)

if res:
    pm=np.mean([abs(r["pos"]-r["ref"]) for r in res]); cm=np.mean([abs(r["chrom"]-r["ref"]) for r in res])
    pr=np.sqrt(np.mean([(r["pos"]-r["ref"])**2 for r in res])); cr=np.sqrt(np.mean([(r["chrom"]-r["ref"])**2 for r in res]))
    print(f"\n=== N={len(res)} subjects ===\nPOS   MAE={pm:.2f} RMSE={pr:.2f} bpm\nCHROM MAE={cm:.2f} RMSE={cr:.2f} bpm")
    json.dump({"res":res,"pos_mae":pm,"chrom_mae":cm,"pos_rmse":pr,"chrom_rmse":cr,"n":len(res)},open(f"{W}/hr_results.json","w"),indent=2)
    print("WROTE hr_results.json")
