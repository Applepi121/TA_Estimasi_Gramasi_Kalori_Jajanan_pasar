"""
Cari ID foto ganda pada export Roboflow, pilih salinan yang cocok dengan folder sumber resmi
(08_Foto_Resize_Zhao), dan (opsional) pindahkan salinan lain ke folder _dihapus.

Dry run (hanya laporan):
  python bersihkan_duplikat.py --root "02_Dataset\\06_Roboflow_v2" --ukuran "02_Dataset\\08_Foto_Resize_Zhao"
Terapkan (pindahkan gambar + mask salinan yang kalah ke <root>\\_dihapus):
  ... --apply
"""
import argparse
import csv
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ALIAS = {"train": ["train"], "valid": ["valid", "val", "validation"], "test": ["test", "testing"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ukuran", required=True)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    root, uk = Path(a.root), Path(a.ukuran)
    src = {p.stem: p for p in uk.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    rows, n_dup = [], 0
    for split, names in ALIAS.items():
        sdir = next((root / n for n in names if (root / n).is_dir()), None)
        if sdir is None:
            continue
        g = defaultdict(list)
        for p in sdir.glob("*.jpg"):
            m = re.match(r"^(.*?)_jpg\.rf\.", p.name)
            g[m.group(1) if m else p.stem].append(p)
        for k, ps in sorted(g.items()):
            if len(ps) < 2:
                continue
            n_dup += 1
            if k not in src:
                rows.append([split, k, "", ";".join(p.name for p in ps), "", "MANUAL: ID tidak ada di folder sumber"])
                continue
            raw = Image.open(src[k])
            refs = [np.array(im.convert("RGB")).astype(float)
                    for im in (raw, ImageOps.exif_transpose(raw))]
            scored = []
            for p in ps:
                im = np.array(Image.open(p).convert("RGB")).astype(float)
                ok = [r for r in refs if r.shape == im.shape]
                mse = min(((im - r) ** 2).mean() for r in ok) if ok else float("inf")
                scored.append((mse, p, im.shape[1::-1]))
            scored.sort(key=lambda x: x[0])
            best = scored[0]
            if best[0] == float("inf") or best[0] > 50:
                rows.append([split, k, "", ";".join(p.name for _, p, _ in scored),
                             f"mse_terbaik={best[0]:.1f}", "MANUAL: tidak ada salinan yang cocok"])
                continue
            for mse, p, size in scored[1:]:
                rows.append([split, k, best[1].name, p.name, f"{best[0]:.1f}/{mse:.1f} ukuran={size}", "HAPUS"])
                if a.apply:
                    dest = root / "_dihapus" / split
                    dest.mkdir(parents=True, exist_ok=True)
                    for f in (p, p.with_name(p.stem + "_mask.png")):
                        if f.exists():
                            shutil.move(str(f), dest / f.name)
    out = root / "laporan_duplikat.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "id", "simpan", "hapus", "mse_simpan/mse_hapus", "status"])
        w.writerows(rows)
    hapus = sum(r[5] == "HAPUS" for r in rows)
    manual = sum(r[5].startswith("MANUAL") for r in rows)
    print(f"ID ganda: {n_dup} | salinan dihapus: {hapus} | perlu cek manual: {manual}")
    print("Mode:", "APPLY (file dipindah ke _dihapus)" if a.apply else "DRY RUN (belum ada file yang dipindah)")
    print("Laporan:", out)


if __name__ == "__main__":
    main()