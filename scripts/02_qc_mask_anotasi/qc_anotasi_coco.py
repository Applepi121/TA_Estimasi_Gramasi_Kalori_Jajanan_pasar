import json
from pathlib import Path
from collections import Counter

ROOT = Path(r"E:\TA_Estimasi_Gramasi_Kalori_Jajanan_pasar\02_Dataset\06_Roboflow_Expert_Asli")

no_ann, bad_poly, tiny, kelas = [], [], [], Counter()
names_per_split = {}

for split in ["train", "valid", "testing"]:
    jpath = ROOT / split / "_annotations.coco.json"
    if not jpath.exists():
        print(f"[!] Tidak ada: {jpath}")
        continue
    coco = json.load(open(jpath, encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    imgs = {i["id"]: i for i in coco["images"]}
    n_ann = Counter(a["image_id"] for a in coco["annotations"])
    names_per_split[split] = len(coco["images"])

    for i in coco["images"]:
        if n_ann[i["id"]] == 0:
            no_ann.append((split, i["file_name"]))

    for a in coco["annotations"]:
        img = imgs[a["image_id"]]
        kelas[cats[a["category_id"]]] += 1
        for seg in a.get("segmentation", []):
            if len(seg) < 6:
                bad_poly.append((split, img["file_name"], cats[a["category_id"]]))
        if a["area"] < 0.001 * img["width"] * img["height"]:
            tiny.append((split, img["file_name"], cats[a["category_id"]], a["area"]))

print("Jumlah gambar per split:", names_per_split)
print("Foto tanpa anotasi:", no_ann)
print("Polygon <3 titik:", bad_poly)
print("Area sangat kecil:", tiny)
print("Distribusi kelas:", kelas)
print("Nama kelas:", sorted(kelas))

# Deteksi indikasi augmentasi Roboflow: foto asal sama muncul berkali-kali
import re
asal = Counter()
for split in names_per_split:
    for i in json.load(open(ROOT / split / "_annotations.coco.json", encoding="utf-8"))["images"]:
        asal[re.sub(r"_jpg\.rf\.[0-9a-f]+\.jpg$", "", i["file_name"])] += 1
dup = {k: v for k, v in asal.items() if v > 1}
print(f"Foto asal yang muncul >1x (indikasi augmentasi/kebocoran): {len(dup)}")