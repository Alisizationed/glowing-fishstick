
import gdown, json
url="https://drive.google.com/drive/folders/1o0XU4gTIo46YfwaWjIgbtCncc-oF44Xk"
files = gdown.download_folder(url=url, skip_download=True, quiet=True)
print("TOTAL_FILES", len(files))
rows=[(getattr(f,"path",str(f)), getattr(f,"id","")) for f in files]
for p,i in rows[:20]:
    print(p, "||", i)
json.dump(rows, open("/mnt/nas500/anastasia_danu_pulse/ubfc_files.json","w"))
print("SAVED ubfc_files.json")
