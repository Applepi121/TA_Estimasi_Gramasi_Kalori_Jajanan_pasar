# TA Estimasi Gramasi dan Kalori Jajanan Pasar

Repository Tugas Akhir untuk estimasi gramasi dan kalori jajanan pasar.

## Struktur Direktori

- `01_Persiapan/` — Persiapan awal proyek
- `02_Dataset/` — Dataset gambar dan label *(tidak diikutkan di Git karena ukuran ~3,4 GB; lihat bagian Dataset di bawah)*
- `03_Pembagian_Dataset/` — File pembagian dataset (`split_assignment.xlsx`)
- `04_Preprocessing/` — Manifest, tabel hasil preprocessing, dan hasil QC
- `05_Pelatihan_Model/` — Direktori pelatihan model *(checkpoints/runs di-ignore oleh Git)*
- `06_Evaluasi/` — Hasil evaluasi baseline dan QC anotasi/mask
- `07_TKPI/` — Referensi/data TKPI
- `08_Laporan/` — Dokumentasi dan lembar pengecekan
- `scripts/` — Skrip pengolahan data dan eksperimen:
  - `scripts/01_dataset_primer/`
  - `scripts/02_qc_mask_anotasi/`
  - `scripts/03_duplikat_dan_nama/`
  - `scripts/04_dataset_sekunder/`
  - `scripts/05_preprocessing/`
  - `scripts/06_eksperimen/`

## Dataset

Folder `02_Dataset/` (~3,4 GB, 15.964 file) tidak disimpan langsung di repository GitHub dan dikecualikan melalui `.gitignore`. Seluruh arsip dataset tersedia di Google Drive (akses publik **Anyone with the link - Viewer**):

- **Link Unduhan Dataset (Google Drive)**: https://drive.google.com/drive/folders/1jkwNb5OaMSLcpvnEcyYh9qjTZD2jD0Sw

Daftar arsip di folder Drive:
- **Dataset Primer (~56 MB + Foto Asli 1,77 GB)**:
  - `01_Foto_Asli.zip`
  - `02_Data_Penimbangan.zip`
  - `03_Label_Gramasi.zip`
  - `05_Dataset_Final.zip`
  - `06_Roboflow_Expert_Asli.zip`
  - `08_Foto_Resize_Zhao.zip`
- **Dataset Sekunder (~1,65 GB, opsional untuk pretraining)**:
  - `07_Dataset_Sekunder_Nutrition5k.zip`
  - `07_Dataset_Sekunder_segmentation-labels.zip`
  - `07_Dataset_Sekunder_Nutrition5k_rgb_part1.zip`
  - `07_Dataset_Sekunder_Nutrition5k_rgb_part2.zip`
  - `07_Dataset_Sekunder_Nutrition5k_rgb_part3.zip`

### Cara Menyiapkan Dataset Setelah Clone

1. Clone repository ini:
   ```bash
   git clone https://github.com/Applepi121/TA_Estimasi_Gramasi_Kalori_Jajanan_pasar.git
   cd TA_Estimasi_Gramasi_Kalori_Jajanan_pasar
   ```
2. Unduh file `.zip` yang dibutuhkan dari Google Drive di atas, lalu ekstrak langsung ke dalam folder `02_Dataset/` di root proyek (setiap arsip sudah membawa nama subfolder masing-masing) sehingga menghasilkan struktur:
   - `02_Dataset/01_Foto_Asli/`
   - `02_Dataset/02_Data_Penimbangan/`
   - `02_Dataset/03_Label_Gramasi/`
   - `02_Dataset/05_Dataset_Final/`
   - `02_Dataset/06_Roboflow_Expert_Asli/`
   - `02_Dataset/07_Dataset_Sekunder/`
   - `02_Dataset/08_Foto_Resize_Zhao/`
