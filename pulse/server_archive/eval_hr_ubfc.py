
import os, sys, json, time
import numpy as np, cv2
from scipy import signal
import gdown

W="/mnt/nas500/anastasia_danu_pulse"
N=int(sys.argv[1]) if len(sys.argv)>1 else 4
FILES=json.load(open(f"{W}/ubfc_files.json"))
idmap={p:i for p,i in FILES}
os.makedirs(f"{W}/cache",exist_ok=True); os.makedirs(f"{W}/data",exist_ok=True)
CASC=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")

# DATASET_2 subjects, sorted numerically
subs=sorted({p.split("/")[1] for p,_ in FILES if p.startswith("DATASET_2/")},
            key=lambda s:int(s.replace("subject","")))

def bandpass(x,fs,lo=0.7,hi=3.0,order=4):
    b,a=signal.butter(order,[lo/(fs/2),hi/(fs/2)],btype="band"); return signal.filtfilt(b,a,x)
def POS(RGB,fs):
    N=len(RGB);H=np.zeros(N);l=int(1.6*fs)
    for n in range(l-1,N):
        m=n-l+1;C=RGB[m:n+1];mu=C.mean(0);Cn=C/(mu+1e-9)
        S=np.array([[0,1,-1],[-2,1,1]])@Cn.T
        h=S[0]+(np.std(S[0])/(np.std(S[1])+1e-9))*S[1];H[m:n+1]+=(h-h.mean())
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
for s in subs[:N]:
    t0=time.time()
    d=f"{W}/data/{s}";os.makedirs(d,exist_ok=True)
    gt=f"{d}/ground_truth.txt";vid=f"{d}/vid.avi"
    cache=f"{W}/cache/{s}.npz"
    gdown.download(id=idmap[f"DATASET_2/{s}/ground_truth.txt"],output=gt,quiet=True)
    if os.path.exists(cache):
        z=np.load(cache);RGB=z["rgb"];fps=float(z["fps"])
    else:
        gdown.download(id=idmap[f"DATASET_2/{s}/vid.avi"],output=vid,quiet=True)
        RGB,fps=extract(vid)
        np.savez_compressed(cache,rgb=RGB,fps=fps)
        os.remove(vid)
    arr=np.loadtxt(gt);ref=float(np.mean(arr[1]))
    hp=hr(POS(RGB,fps),fps);hc=hr(CHROM(RGB,fps),fps)
    res.append({"s":s,"ref":ref,"pos":hp,"chrom":hc,"frames":len(RGB),"fps":fps,"sec":round(time.time()-t0,1)})
    print(f"{s}: ref={ref:.1f} POS={hp:.1f} CHROM={hc:.1f} frames={len(RGB)} ({res[-1]['sec']}s)",flush=True)

pos_mae=np.mean([abs(r["pos"]-r["ref"]) for r in res]);chrom_mae=np.mean([abs(r["chrom"]-r["ref"]) for r in res])
pos_rmse=np.sqrt(np.mean([(r["pos"]-r["ref"])**2 for r in res]));chrom_rmse=np.sqrt(np.mean([(r["chrom"]-r["ref"])**2 for r in res]))
print(f"\n=== N={len(res)} subjects ===")
print(f"POS   MAE={pos_mae:.2f}  RMSE={pos_rmse:.2f} bpm")
print(f"CHROM MAE={chrom_mae:.2f}  RMSE={chrom_rmse:.2f} bpm")
json.dump({"res":res,"pos_mae":pos_mae,"chrom_mae":chrom_mae,"pos_rmse":pos_rmse,"chrom_rmse":chrom_rmse},
          open(f"{W}/hr_results.json","w"),indent=2)
print("WROTE hr_results.json")
