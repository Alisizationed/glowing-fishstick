
import os, json, re
os.environ.setdefault("KAGGLE_USERNAME","token")
from kaggle.api.kaggle_api_extended import KaggleApi
api=KaggleApi(); api.authenticate()
names=set(); token=None
for _ in range(20):
    r=api.dataset_list_files("ashfakyeafi/ubfc-2", page_token=token)
    for f in r.files: names.add(f.name)
    token=getattr(r,"nextPageToken",None)
    if not token: break
subs=sorted({m.group(1) for n in names for m in [re.match(r"(subject\d+)/", n)] if m}, key=lambda s:int(s[7:]))
print("N_SUBJECTS", len(subs))
print(",".join(subs))
json.dump(subs, open("/mnt/nas500/anastasia_danu_pulse/kaggle_subjects.json","w"))
