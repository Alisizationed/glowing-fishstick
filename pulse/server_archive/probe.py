
import json, os, gdown
W="/mnt/nas500/anastasia_danu_pulse"
FILES=json.load(open(f"{W}/ubfc_files.json")); idmap={p:i for p,i in FILES}
os.makedirs(f"{W}/probe",exist_ok=True)
# spread of small ground-truth files across both datasets
tests=[p for p,_ in FILES if p.endswith("ground_truth.txt")]
import re
tests=sorted(tests, key=lambda p:int(re.search(r"subject(\d+)",p).group(1)))
pick=[tests[0],tests[len(tests)//4],tests[len(tests)//2],tests[3*len(tests)//4],tests[-1]]
pick+=[p for p,_ in FILES if p.endswith("gtdump.xmp")][:2]
for p in pick:
    out=f"{W}/probe/{p.replace('/','_')}"
    try:
        r=gdown.download(id=idmap[p],output=out,quiet=True)
        ok = r and os.path.exists(out) and os.path.getsize(out)>50
        print(("OK  " if ok else "FAIL")+f" {p} size={os.path.getsize(out) if os.path.exists(out) else 0}")
    except Exception as e:
        print(f"ERR {p}: {str(e)[:60]}")
