"""
QC dataset segmentasi semantik (export Roboflow "Semantic Segmentation Masks").

Struktur: <root>/{train,valid,testing}/ berisi X.jpg + X_mask.png, dan _classes.csv

Pemakaian:
  python qc_mask.py --root "02_Dataset\\06_Roboflow_Expert_Asli" --out "06_Evaluasi\\qc_mask"
"""
import argparse
import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from scipy import ndimage
except ImportError:
    ndimage = None

SPLITS = ["train", "valid", "test"]
ALIAS = {"train": ["train"], "valid": ["valid", "val", "validation"],
         "test": ["test", "testing"]}
IMG_EXT = {".jpg", ".jpeg", ".png"}
PAL = [(0, 0, 0), (255, 0, 0), (0, 200, 0), (0, 120, 255), (255, 160, 0),
       (200, 0, 200), (0, 200, 200), (255, 255, 0)]  # warna tetap per nilai kelas


def base_name(fname):
    m = re.match(r"^(.*?)_(jpg|jpeg|png)\.rf\.[0-9a-f]+", fname, re.I)
    return m.group(1) if m else Path(fname).stem


def read_classes(sdir):
    f = sdir / "_classes.csv"
    if not f.exists():
        return None
    out = {}
    with open(f, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            r = {k.strip(): (v or "").strip() for k, v in r.items() if k}
            out[int(r["Pixel Value"])] = r["Class"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="qc_mask")
    ap.add_argument("--min_class_frac", type=float, default=0.001)
    ap.add_argument("--fg_min", type=float, default=0.01)
    ap.add_argument("--fg_max", type=float, default=0.95)
    ap.add_argument("--sample", type=int, default=0,
                    help="simpan overlay N gambar acak per split untuk review visual")
    ap.add_argument("--speck_px", type=int, default=50,
                    help="komponen terhubung lebih kecil dari ini dianggap noise")
    a = ap.parse_args()

    root, out = Path(a.root), Path(a.out)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    (out / "sampel_visual").mkdir(parents=True, exist_ok=True)
    img_with_class = {s_: Counter() for s_ in SPLITS}
    issues, flagged = [], {}
    pix = {s: Counter() for s in SPLITS}
    n_img = Counter()
    sizes = Counter()
    bases = defaultdict(set)
    all_classes = {}

    def flag(split, fname, issue, detail=""):
        issues.append(dict(split=split, file=fname, issue=issue, detail=detail))
        flagged.setdefault((split, fname), []).append(issue)

    for split in SPLITS:
        sdir = next((root / n for n in ALIAS[split] if (root / n).is_dir()), None)
        if sdir is None:
            print(f"[lewati] folder split '{split}' tidak ditemukan")
            continue
        classes = read_classes(sdir)
        if classes is None:
            print(f"[peringatan] {sdir / '_classes.csv'} tidak ada")
        else:
            all_classes[split] = classes

        files = sorted(p for p in sdir.iterdir()
                       if p.suffix.lower() in IMG_EXT and not p.stem.endswith("_mask"))
        mask_files = {p.name for p in sdir.glob("*_mask.png")}
        sample_set = set(random.Random(0).sample([p.name for p in files],
                                                 min(a.sample, len(files)))) if a.sample else set()
        used = set()
        for img_p in files:
            n_img[split] += 1
            bases[base_name(img_p.name)].add(split)
            mname = img_p.stem + "_mask.png"
            if mname not in mask_files:
                flag(split, img_p.name, "mask_hilang")
                continue
            used.add(mname)
            img = Image.open(img_p)
            mk = Image.open(sdir / mname)
            sizes[img.size] += 1
            if img.size != mk.size:
                flag(split, img_p.name, "ukuran_gambar_mask_beda", f"{img.size} vs {mk.size}")
                continue
            m = np.array(mk)
            if m.ndim == 3:
                flag(split, img_p.name, "mask_bukan_1_channel", str(m.shape))
                m = m[..., 0]
            vals, cnt = np.unique(m, return_counts=True)
            total = m.size
            for v in vals:
                if int(v) != 0:
                    img_with_class[split][int(v)] += 1
            for v, c in zip(vals, cnt):
                pix[split][int(v)] += int(c)
                if classes is not None and int(v) not in classes:
                    flag(split, img_p.name, "nilai_piksel_tidak_ada_di_classes", str(int(v)))
                if int(v) != 0 and c / total < a.min_class_frac:
                    flag(split, img_p.name, "kelas_terlalu_kecil", f"nilai {int(v)}: {c / total:.5f}")
            fg = (m != 0).mean()
            if fg == 0:
                flag(split, img_p.name, "mask_kosong")
            elif fg < a.fg_min or fg > a.fg_max:
                flag(split, img_p.name, "proporsi_foreground_ekstrem", f"{fg:.3f}")
            if ndimage is not None:
                for v in vals:
                    if int(v) == 0:
                        continue
                    lab, n = ndimage.label(m == v)
                    if n:
                        sz = np.bincount(lab.ravel())[1:]
                        k = int((sz < a.speck_px).sum())
                        if k:
                            flag(split, img_p.name, "noise_komponen_kecil",
                                 f"nilai {int(v)}: {k} komponen < {a.speck_px}px")
            is_flag = (split, img_p.name) in flagged
            if is_flag or img_p.name in sample_set:
                base = np.array(img.convert("RGB")).astype(float)
                col = np.zeros_like(base)
                for v in vals:
                    col[m == v] = PAL[int(v) % len(PAL)]
                blend = np.where((m != 0)[..., None], 0.5 * base + 0.5 * col, base)
                dest = out / ("overlays" if is_flag else "sampel_visual")
                Image.fromarray(blend.astype(np.uint8)).save(dest / f"{split}__{img_p.stem}.png")
        for orphan in sorted(mask_files - used):
            flag(split, orphan, "mask_tanpa_gambar")

    for b, sp in bases.items():
        if len(sp) > 1:
            flag(",".join(sorted(sp)), b, "kemungkinan_leakage_antar_split")

    with open(out / "qc_report.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["split", "file", "issue", "detail"])
        wr.writeheader()
        wr.writerows(issues)

    print("\n== Jumlah gambar per split ==", dict(n_img))
    print("\n== Kelas (dari _classes.csv) ==")
    for s, c in all_classes.items():
        print(s, c)
    print("\n== Proporsi piksel per nilai kelas ==")
    for s in SPLITS:
        tot = sum(pix[s].values())
        if tot:
            print(s, {k: round(v / tot, 4) for k, v in sorted(pix[s].items())})
    print("\n== Jumlah GAMBAR yang memuat tiap kelas ==")
    for s_ in SPLITS:
        if n_img[s_]:
            print(s_, dict(sorted(img_with_class[s_].items())))
    print("\n== Resolusi (w,h): jumlah ==")
    for k, v in sizes.most_common():
        print(k, v)
    print("\n== Ringkasan masalah ==")
    for k, v in Counter(i["issue"] for i in issues).most_common():
        print(f"{k}: {v}")
    if ndimage is None:
        print("(scipy tidak terpasang: cek noise_komponen_kecil dilewati)")
    print(f"\nTotal gambar kena flag: {len(flagged)} | laporan: {out / 'qc_report.csv'}")


if __name__ == "__main__":
    main()
