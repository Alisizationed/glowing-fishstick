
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
def spec(x,fs,lo=0.7,hi=3.0):
    x=bp(signal.detrend(x),fs,lo,hi);f,P=signal.periodogram(x,fs,window="hann",nfft=max(4096,len(x)))
    m=(f>=lo)&(f<=hi);return f[m],P[m]
def hr_plain(x,fs,lo=0.7,hi=3.0):
    f,P=spec(x,fs,lo,hi);return f[np.argmax(P)]*60
def hr_harm(x,fs,lo=0.7,hi=3.0):
    f,P=spec(x,fs,lo,hi);i0=np.argmax(P);f0=f[i0];p0=P[i0]
    for div in (2,3):
        fs_=f0/div
        if fs_>=lo:
            sel=(f>=fs_-0.12)&(f<=fs_+0.12)
            if sel.any() and P[sel].max()>=0.5*p0: return f[sel][np.argmax(P[sel])]*60
    return f0*60
def hr_cap(x,fs,lo=0.7,hi=2.0):  # 120 bpm cap
    return hr_plain(x,fs,lo,hi)

rows=[]
for fp in sorted(glob.glob(f"{W}/cache2/*.npz"),key=lambda p:int(''.join(filter(str.isdigit,p.split('/')[-1])))):
    z=np.load(fp);RGB=z["rgb"];fs=float(z["fps"]);ref=float(z["ref"]);s=fp.split('/')[-1][:-4]
    c=CHROM(RGB,fs);p=POS(RGB,fs)
    rows.append(dict(s=s,ref=ref,
        base=hr_plain(c,fs),harm=hr_harm(c,fs),cap=hr_cap(c,fs),
        pharm=hr_harm(p,fs)))
def rep(k):
    e=np.array([abs(r[k]-r["ref"]) for r in rows])
    return f"MAE={e.mean():5.2f} RMSE={np.sqrt((e**2).mean()):5.2f} med={np.median(e):4.2f} max={e.max():5.1f}"
for r in rows:
    print(f"{r['s']:>9} ref={r['ref']:6.1f}  base={r['base']:6.1f}  harm={r['harm']:6.1f}  cap={r['cap']:6.1f}")
print("\nCHROM base      :",rep("base"))
print("CHROM +harmonic :",rep("harm"))
print("CHROM cap@120   :",rep("cap"))
print("POS   +harmonic :",rep("pharm"))
