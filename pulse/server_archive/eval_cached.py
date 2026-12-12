
import glob, numpy as np
from scipy import signal
W="/mnt/nas500/anastasia_danu_pulse"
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
def hr_whole(x,fs,lo=0.7,hi=3.0):
    x=bp(signal.detrend(x),fs,lo,hi);f,P=signal.periodogram(x,fs,window="hann",nfft=max(2048,len(x)))
    m=(f>=lo)&(f<=hi);return f[m][np.argmax(P[m])]*60
def hr_windowed(x,fs,lo=0.7,hi=3.0,win=10.0,step=1.0):
    x=signal.detrend(x);L=int(win*fs);S=int(step*fs);hrs=[]
    for s0 in range(0,max(1,len(x)-L+1),S):
        seg=bp(x[s0:s0+L],fs,lo,hi)
        f,P=signal.periodogram(seg,fs,window="hann",nfft=max(2048,len(seg)))
        m=(f>=lo)&(f<=hi);hrs.append(f[m][np.argmax(P[m])]*60)
    return float(np.median(hrs)) if hrs else hr_whole(x,fs,lo,hi)

rows=[]
for fp in sorted(glob.glob(f"{W}/cache/*.npz"), key=lambda p:int(''.join(filter(str.isdigit,p.split('/')[-1])))):
    z=np.load(fp);RGB=z["rgb"];fs=float(z["fps"]);ref=float(z["ref"])
    p=POS(RGB,fs);c=CHROM(RGB,fs)
    rows.append(dict(s=fp.split('/')[-1][:-4],ref=ref,
        posW=hr_windowed(p,fs),chrW=hr_windowed(c,fs),
        posB=hr_whole(p,fs),chrB=hr_whole(c,fs)))
def rep(key):
    e=np.array([abs(r[key]-r["ref"]) for r in rows])
    return f"MAE={e.mean():5.2f}  RMSE={np.sqrt((e**2).mean()):5.2f}  median|e|={np.median(e):4.2f}  max={e.max():5.1f}"
print("                     "+"  ".join(f"{r['s']:>9}" for r in rows))
print("ref            "+" ".join(f"{r['ref']:6.1f}" for r in rows))
print("POS windowed   "+" ".join(f"{r['posW']:6.1f}" for r in rows))
print("CHROM windowed "+" ".join(f"{r['chrW']:6.1f}" for r in rows))
print()
print("POS  whole-clip :", rep("posB"))
print("POS  windowed   :", rep("posW"))
print("CHROM whole-clip:", rep("chrB"))
print("CHROM windowed  :", rep("chrW"))
# fusion: pick POS/CHROM agreement-based
fuse=[]
for r in rows:
    cand=r["posW"] if abs(r["posW"]-r["chrW"])<8 else np.median([r["posW"],r["chrW"],r["posB"],r["chrB"]])
    fuse.append(abs(cand-r["ref"]))
fuse=np.array(fuse)
print("FUSION (POS/CHROM):", f"MAE={fuse.mean():5.2f}  RMSE={np.sqrt((fuse**2).mean()):5.2f}  median|e|={np.median(fuse):4.2f}")
