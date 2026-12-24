import json
import numpy as np
from pathlib import Path
from PIL import Image

b = Path(r"02_Dataset\07_Dataset_Sekunder\segmentation-labels")
for d in ["_cutout.png", "_pseudo.png"]:
    fs = sorted((b / d).glob("*.png"))
    print(d, "jumlah:", len(fs))
    for f in fs[:3]:
        im = Image.open(f)
        a = np.array(im)
        flat = a.reshape(-1, a.shape[-1]) if a.ndim == 3 else a.reshape(-1, 1)
        u = np.unique(flat, axis=0)
        print("  ", f.name, im.size, im.mode, "warna/nilai unik:", len(u), u[:6].tolist())

j = sorted((b / ".json").glob("*.json"))
print(".json jumlah:", len(j))
t = open(j[0], encoding="utf-8").read()
print(j[0].name, len(t), "karakter")
print(t[:600])
d = json.loads(t)
print("kunci:", list(d.keys())[:12])
for k in ("shapes", "objects", "labels"):
    if k in d:
        print(k, "->", str(d[k])[:300])