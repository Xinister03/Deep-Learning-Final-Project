# Pilah Sampah

Aplikasi Streamlit untuk mengklasifikasikan foto sampah ke 12 jenis, lengkap dengan Grad-CAM dan panduan pemilahan.

## Hasil model
Tiga arsitektur dilatih di Google Colab ([klasifikasi_sampah_DL.ipynb](klasifikasi_sampah_DL.ipynb)). Hasil pada data uji:

| Model | Akurasi | F1 macro | Parameter | Ukuran | Inferensi |
|---|---|---|---|---|---|
| CustomCNN | 72,7% | 0,688 | 0,42 jt | 5,2 MB | 2,2 ms |
| MobileNetV2 | 94,8% | 0,927 | 2,27 jt | 21,9 MB | 7,9 ms |
| **EfficientNetB0** | **96,7%** | **0,956** | 4,06 jt | 29,1 MB | 9,6 ms |

Aplikasi memakai **EfficientNetB0** (`best_garbage_model.keras`). Datanya tidak seimbang (misalnya `clothes` 3.727 gambar latih, `brown-glass` 425), jadi F1 macro dipakai sebagai acuan utama. Grafik, confusion matrix, dan laporan per kelas ada di folder `hasil_project/`.

Kelas: battery, biological, brown-glass, cardboard, clothes, green-glass, metal, paper, plastic, shoes, trash, white-glass.

## Isi folder
    app.py                     aplikasi Streamlit
    requirements.txt           versi library yang sudah diuji
    best_garbage_model.keras   model terbaik (EfficientNetB0)
    class_names.json           urutan kelas sesuai output model
    .streamlit/config.toml     tema aplikasi
    hasil_project/             hasil training dan evaluasi
    klasifikasi_sampah_DL.ipynb  notebook training (khusus Colab)

## Instalasi dan menjalankan (Python 3.10–3.12)

    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # macOS/Linux
    pip install -r requirements.txt
    streamlit run app.py

Buka http://localhost:8501. Izinkan akses kamera jika ingin memakai kamera.

Halaman aplikasi: **Beranda**, **Periksa sampah** (unggah/kamera, hasil, Grad-CAM, probabilitas semua kelas), **Riwayat** (bisa diunduh CSV), **Cara penggunaan**, dan **Tentang model**.

## Catatan versi
Model disimpan di Colab dengan Keras 3.15.1, sedangkan Python 3.10 hanya bisa memasang Keras sampai 3.12.4. `app.py` punya fungsi `_patch_keras_compat()` yang mengabaikan field konfigurasi baru (`input_axes`, `renorm`, `quantization_config`) saat model dimuat. Arsitektur dan bobot tidak berubah.

Kalau memakai Python 3.11 atau lebih baru, Anda bisa menyamakan versi dengan Colab (`pip install keras==3.15.1`). Fungsi kompatibilitas tidak berpengaruh apa-apa pada versi itu.

## Menyiapkan ulang model (di Colab, setelah training)

```python
import json, shutil, tensorflow as tf, keras
from google.colab import files
shutil.copy(ckpts[BEST_NAME], "best_garbage_model.keras")
with open("class_names.json", "w") as f:
    json.dump(CLASS_NAMES, f)
files.download("best_garbage_model.keras")
files.download("class_names.json")
print(BEST_NAME, "| tensorflow", tf.__version__, "| keras", keras.__version__)
```

## Keterbatasan
- Model hanya mengenal 12 kelas di atas; benda lain tetap dipaksa masuk salah satunya. Aplikasi memberi peringatan bila keyakinan di bawah 60%.
- Foto gelap, buram, atau berisi banyak benda menurunkan akurasi.
- Warna tempat sampah mengikuti panduan umum dan bisa berbeda di tiap lokasi.
