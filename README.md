# Pilah Sampah

Aplikasi Streamlit untuk klasifikasi jenis sampah, lengkap dengan Grad-CAM dan panduan pemilahan.

## Isi folder
    app.py
    requirements.txt
    README.md
    best_garbage_model.keras   <- hasil training
    class_names.json           <- hasil training

## Menyiapkan model (di Colab, setelah training selesai)
Jalankan sel ini, lalu pindahkan kedua file yang terunduh ke folder aplikasi:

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

## Instalasi dan menjalankan (Python 3.10–3.12)

    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # macOS/Linux
    pip install -r requirements.txt
    streamlit run app.py

Buka http://localhost:8501. Izinkan akses kamera jika ingin memakai kamera.

## Jika model gagal dimuat
Samakan versi dengan yang tercetak di Colab, misalnya `pip install tensorflow==X.Y.Z keras==A.B.C`.
