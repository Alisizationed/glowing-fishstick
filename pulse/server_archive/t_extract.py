
import glob, numpy as np, cv2
from scipy import signal
W="/mnt/nas500/anastasia_danu_pulse"
vid=glob.glob(f"{W}/data/subject3/**/vid.avi",recursive=True)[0]
gt=glob.glob(f"{W}/data/subject3/**/ground_truth.txt",recursive=True)[0]
cap=cv2.VideoCapture(vid);fps=cap.get(cv2.CAP_PROP_FPS) or 30.0
CASC=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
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
        roi=fr[y+int(0.1*h):y+int(0.9*h),x+int(0.2*w):x+int(0.8*w)]
        if roi.size:tr.append([roi[:,:,2].mean(),roi[:,:,1].mean(),roi[:,:,0].mean()])
    i+=1
cap.release()
RGB=np.array(tr,float);print("frames",len(RGB),"fps",round(fps,2))
def bp(x,fs,lo=0.7,hi=3.0):
    b,a=signal.butter(4,[lo/(fs/2),hi/(fs/2)],btype="band");return signal.filtfilt(b,a,x)
n=len(RGB);H=np.zeros(n);l=int(1.6*fps)
for k in range(l-1,n):
    m=k-l+1;C=RGB[m:k+1];mu=C.mean(0);Cn=C/(mu+1e-9)
    S=np.array([[0,1,-1],[-2,1,1]])@Cn.T
    h=S[0]+(np.std(S[0])/(np.std(S[1])+1e-9))*S[1];H[m:k+1]+=(h-h.mean())
x=bp(H,fps);f,P=signal.periodogram(x,fps,window="hann",nfft=max(2048,len(x)))
mk=(f>=0.7)&(f<=3.0);hrpos=f[mk][np.argmax(P[mk])]*60
arr=np.loadtxt(gt);ref=float(np.mean(arr[1]))
print(f"POS_HR={hrpos:.1f}  REF={ref:.1f}  err={hrpos-ref:+.1f}")
