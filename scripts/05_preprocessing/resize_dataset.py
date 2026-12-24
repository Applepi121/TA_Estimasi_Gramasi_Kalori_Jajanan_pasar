import os
from PIL import Image, ImageOps

input_folder = r"E:\TA_Estimasi_Gramasi_Kalori_Jajanan_pasar\02_Dataset\01_Foto_Asli"
output_folder = r"E:\TA_Estimasi_Gramasi_Kalori_Jajanan_pasar\02_Dataset\08_Foto_Resize_Zhao"
target_size = (640, 480)

os.makedirs(output_folder, exist_ok=True)

valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
files = [f for f in os.listdir(input_folder) if f.lower().endswith(valid_extensions)]
total_files = len(files)
rotated_count = 0

print(f"Memproses {total_files} gambar...")

for i, filename in enumerate(files, start=1):
    input_path = os.path.join(input_folder, filename)
    output_path = os.path.join(output_folder, filename)

    with Image.open(input_path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")

        width, height = img.size
        if height > width:
            img = img.transpose(Image.Transpose.ROTATE_270)
            rotated_count += 1

        resized_img = img.resize(target_size, Image.Resampling.LANCZOS)
        resized_img.save(output_path, quality=95)

    if i % 25 == 0 or i == total_files:
        print(f"Progres: {i}/{total_files} gambar selesai...")

print(f"Selesai! {rotated_count} foto portrait diputar ke landscape.")
print(f"Semua {total_files} gambar ukuran 640x480 tersimpan di: {output_folder}")