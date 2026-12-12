
import os, sys, json, time, glob, subprocess, zipfile
import numpy as np, cv2
from scipy import signal
W="/mnt/nas500/anastasia_danu_pulse"; DS="ashfakyeafi/ubfc-2"
subs=json.load(open(f"{W}/kaggle_subjects.json"))
os.makedirs(f"{W}/cache2",exist_ok=True); os.makedirs(f"{W}/vids",exist_ok=True)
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
    h=glob.glob(f"{d}/**/{name}",recursive=True)
    if not h: raise FileNotFoundError(name)
    return h[0]

def skin_mean(roi):
    if roi.size==0: return None
    y=cv2.cvtColor(roi,cv2.COLOR_BGR2YCrCb)
    cr=y[:,:,1]; cb=y[:,:,2]
    mask=(cr>=133)&(cr<=173)&(cb>=77)&(cb<=127)
    if mask.sum()<40:
        m=roi.reshape(-1,3).mean(0)
    else:
        m=roi[mask].mean(0)
    return np.array([m[2],m[1],m[0]])  # RGB
REG=[(0.30,0.08,0.70,0.26),(0.10,0.55,0.34,0.82),(0.66,0.55,0.90,0.82)]  # forehead,L,R cheek
def extract2(vid):
    cap=cv2.VideoCapture(vid); fps=cap.get(cv2.CAP_PROP_FPS) or 30.0
    tr=[]; sbox=None; i=0
    while True:
        ok,fr=cap.read()
        if not ok: break
        if i%8==0:
            g=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY)
            fc=CASC.detectMultiScale(g,1.2,5,minSize=(140,140))
            if len(fc):
                b=np.array(max(fc,key=lambda z:z[2]*z[3]),float)
                sbox=b if sbox is None else 0.7*sbox+0.3*b
        if sbox is None: i+=1; continue
        x,y,w,h=sbox.astype(int)
        vals=[]
        for (fx0,fy0,fx1,fy1) in REG:
            rx0,ry0=max(0,x+int(fx0*w)),max(0,y+int(fy0*h)); rx1,ry1=x+int(fx1*w),y+int(fy1*h)
            v=skin_mean(fr[ry0:ry1,rx0:rx1])
            if v is not None: vals.append(v)
        if vals: tr.append(np.mean(vals,axis=0))
        i+=1
    cap.release(); return np.array(tr,float),fps

def bp(x,fs,lo=0.7,hi=3.0,order=4):
    b,a=signal.butter(order,[lo/(fs/2),hi/(fs/2)],btype="band");return signal.filtfilt(b,a,x)
def POS(RGB,fs):
    n=len(RGB);H=np.zeros(n);l=int(1.6*fs)
    for k in range(l-1,n):
        m=k-l+1;C=RGB[m:k+1];mu=C.mean(0);Cn=C/(mu+1e-9)
        S=np.array([[0,1,-1],[-2,1,1]])@Cn.T
        h=S[0]+(np.std(S[0])/(np.std(S[1])+1e-9))*S[1];H[m:k+1]+=(h-h.mean())
    return H
def CHROM(RGB,fs):
    Rn=RGB[:,0]/(RGB[:,0].mean()+1e-9);Gn=RGB[:,1]/(RGB[:,1].mean()+1e-9);Bn=RGB[:,2]/(RGB[:,2].mean()+1e-9)
    Xf=bp(3*Rn-2*Gn,fs);Yf=bp(1.5*Rn+Gn-1.5*Bn,fs)
    a=np.std(Xf)/(np.std(Yf)+1e-9);return Xf-a*Yf
def hrv(x,fs,lo=0.7,hi=3.0):
    x=bp(signal.detrend(x),fs,lo,hi);f,P=signal.periodogram(x,fs,window="hann",nfft=max(4096,len(x)))
    m=(f>=lo)&(f<=hi);return f[m][np.argmax(P[m])]*60

res=[]
for s in subs:
    t0=time.time(); cache=f"{W}/cache2/{s}.npz"; d=f"{W}/vids/{s}"
    try:
        if not os.path.exists(cache):
            if not glob.glob(f"{d}/**/vid.avi",recursive=True):
                kag(f"{s}/ground_truth.txt",d); kag(f"{s}/vid.avi",d)
            gt=find1(d,"ground_truth.txt"); ref=float(np.mean(np.loadtxt(gt)[1]))
            RGB,fps=extract2(find1(d,"vid.avi"))
            np.savez_compressed(cache,rgb=RGB,fps=fps,ref=ref)
        z=np.load(cache);RGB=z["rgb"];fps=float(z["fps"]);ref=float(z["ref"])
        hp=hrv(POS(RGB,fps),fps);hc=hrv(CHROM(RGB,fps),fps)
        res.append(dict(s=s,ref=ref,pos=hp,chrom=hc))
        print(f"{s}: ref={ref:.1f} POS={hp:.1f}({hp-ref:+.1f}) CHROM={hc:.1f}({hc-ref:+.1f}) frames={len(RGB)} ({time.time()-t0:.0f}s)",flush=True)
    except Exception as e:
        print(f"{s}: ERR {type(e).__name__} {str(e)[:100]}",flush=True)
if res:
    for key in ("pos","chrom"):
        e=np.array([abs(r[key]-r["ref"]) for r in res])
        print(f"{key.upper():5} MAE={e.mean():.2f} RMSE={np.sqrt((e**2).mean()):.2f} med={np.median(e):.2f} max={e.max():.1f}")
    json.dump(res,open(f"{W}/hr_results2.json","w"),indent=2)
