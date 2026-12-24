import os
import re

# 1. Path lengkap ke folder train Anda
folder_target = r"E:\TA_Estimasi_Gramasi_Kalori_Jajanan_pasar\02_Dataset\06_Roboflow_Expert_Asli\train"

# 2. Batas nomor yang diproses: HANYA nomor 169 s.d. 499
BATAS_BAWAH_TETAP = 168   # TR0001 s.d. TR0168 tidak diubah
BATAS_ATAS_PROSES = 499   # TR0500 ke atas tidak diubah

# 3. Daftar hash unik di rentang 496-499 yang DIKECUALIKAN (tidak ikut di-rename)
HASH_DIKECUALIKAN = (
    "2d2556ab8ae1d62b56bc7e7e1b67139e",  # TR0496 yang dikecualikan
    "aea42a5bebe523eaef63f7207bb96a35",  # TR0497 yang dikecualikan
    "f84f9f7b77f0da8260df1bc862561379",  # TR0498 yang dikecualikan
    "b31042fa9c61243a663f6d7ec4c30e65",  # TR0499 yang dikecualikan
)

files = os.listdir(folder_target)
kelompok_file = {}

for f in files:
    full_path = os.path.join(folder_target, f)
    if not os.path.isfile(full_path):
        continue

    # Lewati file yang masuk dalam 4 pasangan pengecualian (gambar maupun _mask)
    if any(h in f for h in HASH_DIKECUALIKAN):
        print(f"[DIKECUALIKAN - TETAP]: {f}")
        continue

    # Cocokkan pola TRxxxx diikuti pemisah (. atau _) dan hash Roboflow
    match = re.match(r"^(TR(\d+)(?:[._]jpg\.rf\.[a-zA-Z0-9]+)?)", f)
    if not match:
        continue

    base_id = match.group(1)
    nomor_tr = int(match.group(2))

    # Lewati TR0001-TR0168 DAN lewati TR0500 ke atas
    if nomor_tr <= BATAS_BAWAH_TETAP or nomor_tr > BATAS_ATAS_PROSES:
        continue

    # Kelompokkan berdasarkan (nomor_tr_lama, base_id) agar gambar + _mask tetap menyatu
    kelompok_file.setdefault((nomor_tr, base_id), []).append(f)

# 4. Urutkan file di rentang 169-499 berdasarkan nomor TR lama dan hash-nya
urutan_kunci = sorted(kelompok_file.keys(), key=lambda x: (x[0], x[1]))

print(f"\nTotal kelompok gambar+mask (rentang 169-499) yang akan dirapatkan: {len(urutan_kunci)}")

# 5. Tahap Rename Sementara (mencegah tabrakan nama)
temp_map = []
nomor_baru = BATAS_BAWAH_TETAP + 1  # Mulai penomoran rapat dari TR0169

for nomor_lama, base_id in urutan_kunci:
    nama_baru_dasar = f"TR{nomor_baru:04d}"
    for nama_lama in kelompok_file[(nomor_lama, base_id)]:
        # Pertahankan bagian setelah 'TRxxxx' (misal: .jpg.rf.xxxx.jpg atau .jpg.rf.xxxx_mask.png)
        sisa_nama = nama_lama[len(f"TR{nomor_lama:04d}"):]

        temp_name = f"__TEMP_{nama_baru_dasar}{sisa_nama}"
        final_name = f"{nama_baru_dasar}{sisa_nama}"

        os.rename(
            os.path.join(folder_target, nama_lama),
            os.path.join(folder_target, temp_name)
        )
        temp_map.append((temp_name, final_name))

    nomor_baru += 1

# 6. Tahap Rename Final
for temp_name, final_name in temp_map:
    os.rename(
        os.path.join(folder_target, temp_name),
        os.path.join(folder_target, final_name)
    )

print(f"Selesai! Rentang 169-499 berhasil dirapatkan dari TR0169 sampai TR{nomor_baru - 1:04d}.")
print("File TR0001-TR0168, 4 pasang pengecualian, serta TR0500 ke atas tetap utuh.")