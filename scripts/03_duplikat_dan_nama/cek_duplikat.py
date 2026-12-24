import re, hashlib
from pathlib import Path
from collections import defaultdict

ROOT = Path(r"E:\TA_Estimasi_Gramasi_Kalori_Jajanan_pasar\02_Dataset\06_Roboflow_Expert_Asli")
grup = defaultdict(list)
for split in ["train", "valid", "testing"]:
    for p in (ROOT / split).glob("*.jpg"):
        b = re.sub(r"_jpg\.rf\.[0-9a-f]+\.jpg$", "", p.name)
        grup[b].append((split, p))

for b, items in sorted(grup.items()):
    if len(items) > 1:
        print(b)
        for split, p in items:
            fh = hashlib.md5(p.read_bytes()).hexdigest()[:8]
            mh = hashlib.md5(p.with_name(p.stem + "_mask.png").read_bytes()).hexdigest()[:8]
            print("   ", split, p.name[:30], "| foto", fh, "| mask", mh)