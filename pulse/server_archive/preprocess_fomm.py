
import glob, cv2, numpy as np, os
W="/mnt/nas500/anastasia_danu_pulse"; F=f"{W}/gen/first-order-model"
CASC=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
def vid(s): return glob.glob(f"{W}/vids/{s}/**/vid.avi",recursive=True)[0]
def crop256(frame, box, pad=0.6):
    x,y,w,h=box; cx,cy=x+w/2,y+h/2; half=int(max(w,h)*(1+pad)/2)
    H,Wd=frame.shape[:2]; x0=max(0,int(cx-half)); y0=max(0,int(cy-half)); x1=min(Wd,int(cx+half)); y1=min(H,int(cy+half))
    c=frame[y0:y1,x0:x1]; return cv2.resize(c,(256,256))
def detect(frame):
    g=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY); f=CASC.detectMultiScale(g,1.2,5,minSize=(120,120))
    return max(f,key=lambda b:b[2]*b[3]) if len(f) else None
# SOURCE = subject3 first good frame
cap=cv2.VideoCapture(vid("subject3")); box=None
for _ in range(60):
    ok,fr=cap.read()
    if not ok: break
    b=detect(fr)
    if b is not None: cv2.imwrite(f"{F}/src.png", crop256(fr,b)); print("src.png saved"); break
cap.release()
# DRIVING = subject4, 300 frames cropped -> mp4
cap=cv2.VideoCapture(vid("subject4")); fps=cap.get(cv2.CAP_PROP_FPS) or 30
vw=cv2.VideoWriter(f"{F}/driving.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (256,256))
box=None; n=0
while n<300:
    ok,fr=cap.read()
    if not ok: break
    b=detect(fr)
    if b is not None: box=b
    if box is None: continue
    vw.write(crop256(fr,box)); n+=1
vw.release(); cap.release(); print("driving.mp4 frames:", n)
print("files:", os.path.exists(f"{F}/src.png"), os.path.getsize(f"{F}/driving.mp4") if os.path.exists(f"{F}/driving.mp4") else 0)
