import hashlib
import html
import inspect
import json
from datetime import datetime
from pathlib import Path

import altair as alt
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "best_garbage_model.keras"
CLASSES_PATH = APP_DIR / "class_names.json"
IMG_SIZE = (224, 224)

CLASSES = {
    12: ["battery", "biological", "brown-glass", "cardboard", "clothes", "green-glass",
         "metal", "paper", "plastic", "shoes", "trash", "white-glass"],
    6: ["cardboard", "glass", "metal", "paper", "plastic", "trash"],
}
# Warna tempat sampah: (nama, latar, teks)
BINS = {
    "organik": ("Organik", "#2E7D32", "#FFFFFF"),
    "anorganik": ("Anorganik (daur ulang)", "#F9C80E", "#1F1F1F"),
    "kertas": ("Kertas", "#1565C0", "#FFFFFF"),
    "b3": ("B3 (berbahaya)", "#C62828", "#FFFFFF"),
    "residu": ("Residu", "#616161", "#FFFFFF"),
    "donasi": ("Donasi atau daur ulang tekstil", "#6A4C93", "#FFFFFF"),
}
GLASS_STEPS = ["Kosongkan dan bilas sisa isinya.", "Lepas tutup logam atau plastik.",
               "Jika pecah, bungkus tebal dan beri label “kaca pecah”."]
GUIDE = {
    "battery": ("Baterai", "b3", ["Jangan dibuang ke tempat sampah biasa.", "Jangan ditusuk atau dibakar; tutup kutubnya dengan selotip.", "Serahkan ke titik kumpul limbah elektronik atau B3."]),
    "biological": ("Sampah organik", "organik", ["Pisahkan dari plastik dan kemasan.", "Tiriskan airnya.", "Olah menjadi kompos bila memungkinkan."]),
    "brown-glass": ("Kaca cokelat", "anorganik", GLASS_STEPS),
    "green-glass": ("Kaca hijau", "anorganik", GLASS_STEPS),
    "white-glass": ("Kaca bening", "anorganik", GLASS_STEPS),
    "glass": ("Kaca", "anorganik", GLASS_STEPS),
    "cardboard": ("Kardus", "kertas", ["Lepas lakban dan staples.", "Pipihkan dan jaga tetap kering.", "Kardus yang berminyak masuk residu."]),
    "paper": ("Kertas", "kertas", ["Jaga tetap kering dan bersih.", "Lepas klip atau sampul plastik.", "Tisu bekas dan kertas berminyak masuk residu."]),
    "metal": ("Logam", "anorganik", ["Bilas sisa makanan atau minuman.", "Pipihkan kaleng minuman.", "Jangan pipihkan atau lubangi kaleng aerosol."]),
    "plastic": ("Plastik", "anorganik", ["Buang sisa cairan lalu bilas.", "Pisahkan tutup dan label.", "Pipihkan botol untuk menghemat tempat."]),
    "clothes": ("Pakaian", "donasi", ["Cuci dan keringkan.", "Donasikan yang masih layak pakai.", "Yang rusak bisa jadi lap atau masuk daur ulang tekstil."]),
    "shoes": ("Sepatu", "donasi", ["Bersihkan dan ikat sepasang.", "Donasikan yang masih layak pakai.", "Yang rusak berat masuk residu."]),
    "trash": ("Residu", "residu", ["Pastikan tidak ada bagian yang bisa didaur ulang.", "Bungkus rapat agar tidak tercecer.", "Buang ke tempat sampah residu."]),
}


def _patch_keras_compat():
    # Kompatibilitas model yang disimpan di Keras >=3.13 (Colab) saat dimuat di Keras 3.12 (Python 3.10)
    targets = (
        (tf.keras.initializers.VarianceScaling, ("input_axes", "output_axes")),
        (tf.keras.layers.BatchNormalization, ("renorm", "renorm_clipping", "renorm_momentum")),
        (tf.keras.layers.Dense, ("quantization_config",)),
    )
    for cls, extra_keys in targets:
        if getattr(cls, "_compat_patched", False):
            continue
        params = inspect.signature(cls.__init__).parameters
        missing = tuple(k for k in extra_keys if k not in params)
        if missing:
            orig = cls.from_config.__func__
            cls.from_config = classmethod(
                lambda c, cfg, _orig=orig, _drop=missing: _orig(
                    c, {k: v for k, v in cfg.items() if k not in _drop}
                )
            )
            cls._compat_patched = True


@st.cache_resource(show_spinner="Memuat model…")
def load_model(path: str, modified: float):
    _patch_keras_compat()
    return tf.keras.models.load_model(path, compile=False)


def load_class_names(n_outputs: int):
    if CLASSES_PATH.exists():
        names = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    else:
        names = CLASSES.get(n_outputs, [])
    if len(names) != n_outputs:
        raise ValueError(f"Daftar kelas ({len(names)}) tidak cocok dengan output model ({n_outputs}).")
    return names


def preprocess(image: Image.Image) -> np.ndarray:
    # Sama dengan notebook: RGB, 224x224, rentang 0-255 (normalisasi ada di dalam model)
    array = np.asarray(image, dtype="float32")
    return tf.round(tf.image.resize(array, IMG_SIZE)).numpy()


def grad_cam(model, array: np.ndarray, class_idx: int) -> np.ndarray:
    targets = {"CustomCNN": "last_conv", "MobileNetV2": "mobilenetv2",
               "EfficientNetB0": "efficientnetb0"}
    target = targets[model.name]
    x = tf.convert_to_tensor(array[None])
    conv = None
    with tf.GradientTape() as tape:
        for layer in model.layers[1:]:
            x = layer(x, training=False)
            if layer.name.startswith(target):
                conv = x
                tape.watch(conv)
        score = tf.math.log(x[:, class_idx] + 1e-8)
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * conv, axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy()


def overlay(image: Image.Image, cam: np.ndarray) -> Image.Image:
    heat = matplotlib.colormaps["jet"](cam)[..., :3] * 255
    heat = Image.fromarray(heat.astype("uint8")).resize(image.size, Image.BILINEAR)
    return Image.blend(image, heat, 0.4)


def bin_box(text: str, bg: str, fg: str):
    st.markdown(
        f'<div style="background:{bg};color:{fg};padding:.85rem 1rem;border-radius:8px;'
        f'font-weight:700;margin-bottom:.5rem">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def history_page():
    st.title("Riwayat pindaian")
    history = st.session_state.get("history")
    if not history:
        st.info("Belum ada pindaian. Buka halaman Periksa sampah untuk memulai.")
        return
    table = pd.DataFrame(history.values())
    st.dataframe(table, hide_index=True, width="stretch")
    col1, col2 = st.columns(2)
    col1.download_button("Unduh riwayat (CSV)", table.to_csv(index=False), "riwayat.csv", "text/csv")
    col2.button("Hapus riwayat", on_click=history.clear)
    st.caption("Riwayat hilang kalau halaman dimuat ulang, jadi unduh kalau mau disimpan.")


def scan_page():
    st.title("Periksa sampah")
    run_scan()


def run_scan():
    if not MODEL_PATH.exists():
        st.error(f"File model tidak ditemukan. Letakkan **{MODEL_PATH.name}** di folder `{APP_DIR}`.")
        return
    try:
        model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
        class_names = load_class_names(model.output_shape[-1])
    except Exception as error:
        st.error(f"Model gagal dimuat. Pastikan versi TensorFlow sama dengan saat training.\n\n{error}")
        return

    source = st.radio("Sumber gambar", ["Unggah gambar", "Kamera"], horizontal=True)
    if source == "Unggah gambar":
        file = st.file_uploader("Pilih file JPG atau PNG", type=["jpg", "jpeg", "png"])
    else:
        file = st.camera_input("Ambil foto")

    if file is None:
        st.info("Unggah atau ambil foto untuk memulai. Satu benda dengan latar polos memberi hasil terbaik.")
        return

    try:
        image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    except Exception:
        st.error("Gambar tidak bisa dibaca. Coba file JPG atau PNG lain.")
        return

    try:
        array = preprocess(image)
        probs = model.predict(array[None], verbose=0)[0]
    except Exception as error:
        st.error(f"Prediksi gagal: {error}")
        return

    best = int(np.argmax(probs))
    label, bin_key, steps = GUIDE.get(class_names[best], (class_names[best], "residu", []))

    history = st.session_state.setdefault("history", {})
    history.setdefault(hashlib.md5(file.getvalue()).hexdigest(), {
        "Waktu": datetime.now().strftime("%d/%m %H:%M"), "Jenis": label, "Buang ke": BINS[bin_key][0], "Keyakinan": f"{probs[best]:.1%}"})

    left, right = st.columns(2, gap="large")
    with left:
        shown = image
        if st.toggle("Tampilkan Grad-CAM"):
            try:
                shown = overlay(image, grad_cam(model, array, best))
                st.caption("Area merah paling memengaruhi prediksi.")
            except Exception as error:
                st.warning(f"Grad-CAM tidak tersedia untuk model ini: {error}")
        st.image(shown, width="stretch")

    with right:
        st.metric("Hasil prediksi", label)
        st.progress(float(probs[best]), text=f"Keyakinan {probs[best]:.1%}")
        if probs[best] < 0.6:
            st.warning("Keyakinan rendah. Periksa sendiri jenis bendanya atau foto ulang.")
        bin_name, bg, fg = BINS[bin_key]
        bin_box(f"Buang ke: {bin_name}", bg, fg)
        st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)))

    st.subheader("Probabilitas semua kelas")
    data = pd.DataFrame({"Kelas": [GUIDE.get(c, (c,))[0] for c in class_names], "Probabilitas": probs})
    chart = alt.Chart(data).mark_bar().encode(
        x=alt.X("Probabilitas:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("Kelas:N", sort="-x", title=None),
        tooltip=["Kelas", alt.Tooltip("Probabilitas:Q", format=".2%")],
    )
    st.altair_chart(chart, width="stretch")
    st.caption("Model hanya mengenal kelas di atas, jadi benda lain tetap dipaksa masuk salah satunya. "
               "Warna tempat sampah bisa berbeda di tiap lokasi.")


def home_page():
    st.title("Pilah dulu, baru buang")
    st.write("Foto satu benda, lalu cari tahu jenisnya dan ke tempat sampah mana ia harus pergi.")
    if st.button("Periksa sampah", type="primary"):
        st.switch_page(SCAN)
    st.subheader("Kenali warna tempat sampah")
    examples = {"organik": "Sisa makanan, daun", "anorganik": "Plastik, logam, kaca",
                "kertas": "Kertas, kardus", "b3": "Baterai",
                "residu": "Tisu bekas, sampah campuran", "donasi": "Pakaian, sepatu"}
    for key, (name, bg, fg) in BINS.items():
        left, right = st.columns([2, 3], vertical_alignment="center")
        with left:
            bin_box(name, bg, fg)
        right.write(examples[key])
    st.caption("Warna tempat sampah bisa berbeda di tiap lokasi.")


def guide_page():
    st.title("Cara penggunaan")
    st.markdown("""
1. Buka halaman **Periksa sampah**.
2. Pilih **Unggah gambar** atau **Kamera**.
3. Masukkan foto satu benda.
4. Baca hasil, skor keyakinan, dan cara membuangnya.
5. Nyalakan **Tampilkan Grad-CAM** untuk melihat bagian yang diperhatikan model.
""")
    st.subheader("Supaya hasilnya akurat")
    st.markdown("- Pakai latar polos dan cahaya terang.\n- Satu benda per foto.\n"
                "- Benda terlihat utuh dan tidak buram.")
    st.subheader("Pertanyaan umum")
    with st.expander("Kenapa hasilnya salah?"):
        st.write("Model hanya mengenal jenis sampah yang dipelajarinya. Foto yang gelap, "
                 "ramai, atau berisi benda lain bisa membuatnya keliru.")
    with st.expander("Apa arti skor keyakinan?"):
        st.write("Seberapa condong model ke satu jenis. Skor tinggi belum tentu benar.")
    with st.expander("Apakah foto saya disimpan?"):
        st.write("Aplikasi ini tidak menulis foto ke disk. Riwayat hanya berisi hasil "
                 "dan hilang saat halaman dimuat ulang.")


def about_page():
    st.title("Tentang model")
    results = APP_DIR / "hasil_project"
    st.write("Tiga arsitektur dilatih di Google Colab pada 12 kelas sampah. "
             "Aplikasi ini memakai model dengan F1 macro tertinggi di data uji.")
    table_path = results / "perbandingan_model.csv"
    if table_path.exists():
        table = pd.read_csv(table_path)
        best = table.loc[table["F1 (macro)"].idxmax()]
        c1, c2, c3 = st.columns(3)
        c1.metric("Model terbaik", best["Model"])
        c2.metric("Akurasi uji", f"{best['Accuracy']:.1%}")
        c3.metric("F1 macro", f"{best['F1 (macro)']:.3f}")
        cols = {"Model": "Model", "Accuracy": "Akurasi", "F1 (macro)": "F1 macro",
                "Parameter (juta)": "Parameter (juta)", "Ukuran file (MB)": "Ukuran (MB)",
                "Inferensi (ms/gambar)": "Inferensi (ms)"}
        st.subheader("Perbandingan model")
        st.dataframe(table[list(cols)].rename(columns=cols).round(3), hide_index=True, width="stretch")
    else:
        st.info("File hasil_project/perbandingan_model.csv tidak ditemukan.")
    split_path = results / "split_per_kelas.csv"
    if split_path.exists():
        st.subheader("Jumlah data per kelas")
        st.dataframe(pd.read_csv(split_path), hide_index=True, width="stretch")
        st.caption("Data tidak seimbang, jadi F1 macro dipakai sebagai acuan utama.")
    figures = [("kurva_training.png", "Kurva training"),
               ("cm_EfficientNetB0.png", "Confusion matrix EfficientNetB0"),
               ("gradcam.png", "Contoh Grad-CAM")]
    for name, caption in figures:
        if (results / name).exists():
            with st.expander(caption):
                st.image(str(results / name), width="stretch")


st.set_page_config(page_title="Pilah Sampah", page_icon="♻️")
HOME = st.Page(home_page, title="Beranda", default=True)
SCAN = st.Page(scan_page, title="Periksa sampah", url_path="periksa")
GUIDE_PAGE = st.Page(guide_page, title="Cara penggunaan", url_path="cara")
HISTORY = st.Page(history_page, title="Riwayat", url_path="riwayat")
ABOUT = st.Page(about_page, title="Tentang model", url_path="tentang")
st.navigation([HOME, SCAN, HISTORY, GUIDE_PAGE, ABOUT], position="top").run()