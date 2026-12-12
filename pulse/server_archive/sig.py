
import gdown, inspect
print("GDOWN", gdown.__version__)
print("SIG", str(inspect.signature(gdown.download_folder)))
