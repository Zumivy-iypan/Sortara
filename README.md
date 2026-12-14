<div align="center">

# 🌿 SORTARA
### *Sort Smarter. Waste Better.*

Aplikasi web klasifikasi sampah cerdas berbasis *Computer Vision* & *Deep Learning* (MobileNetV2 Transfer Learning) untuk membantu pemilahan sampah ke dalam 6 kategori baku, dilengkapi rekomendasi penanganan, panduan warna tempat sampah, dan edukasi dampak lingkungan.

---

[![Live Website](https://img.shields.io/badge/🌐_Live_Website-sortara.web.id-10B981?style=for-the-badge&logo=googlechrome&logoColor=white)](https://sortara.web.id)
<br>
[![Version](https://img.shields.io/badge/Version-v1.2.1-111111)](https://github.com/Zumivy-iypan/Sortara/releases/tag/v1.2.1)
[![Python Version](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-6ms_Inference-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-FF6F00?logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![Tests](https://img.shields.io/badge/Tests-70%20Passed-brightgreen?logo=pytest&logoColor=white)](https://pytest.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> 🚀 **Aplikasi telah resmi go-live dan dapat diakses publik secara online di: [https://sortara.web.id](https://sortara.web.id)**

</div>

---

## 🌐 Akses Aplikasi Online (Production)

Aplikasi SORTARA telah aktif di cloud server dan siap digunakan oleh publik:

| Keterangan | Tautan / Detail |
| :--- | :--- |
| **Domain Utama** | 🔗 [https://sortara.web.id](https://sortara.web.id) |
| **Alternatif (WWW)** | 🔗 [https://www.sortara.web.id](https://www.sortara.web.id) |
| **Keamanan** | Enkripsi SSL/TLS (Let's Encrypt HTTPS) & Proteksi CSRF |
| **Infrastruktur** | AWS Cloud (EC2 Ubuntu) + Reverse Proxy Nginx + Systemd Daemon |

---

## 📌 Fitur Utama

- **Live Scanning Real-Time (Fitur Unggulan):**
  Kamera otomatis aktif dengan **Smart Mirror** (kamera depan PC/HP tampil cermin natural, sedangkan kamera belakang HP tampil normal tanpa mirror) dan pelacakan AR bergerak berbasis MediaPipe (`ObjectDetector efficientdet_lite2` + `FaceDetector` + `HandLandmarker`) yang mengabaikan manusia dan barang latar/pameran pada tampilan awal bersih. Memotong objek secara persegi 1:1, menandai objek yang dipindai berulang dengan keyakinan `< 20%` sebagai **Bukan Sampah**, serta menampilkan kategori, warna tong, keyakinan (%), dan penjelasan singkat secara langsung di bawah kamera.
- **Klasifikasi Sampah 6 Kategori Baku (`94,44%` Test Accuracy):**
  Mengenali sampah kategori **Kaca**, **Kertas**, **Logam**, **Organik**, **Plastik**, dan **Residu** menggunakan model transfer learning **MobileNetV2** (`4.197` foto tervalidasi) dengan akselerasi **ONNX Runtime + 2-view TTA (~6 ms/frame)** dan *lazy loading* startup (~0,6 detik).
- **Tiga Metode Input Foto Fleksibel:**
  Mendukung pengambilan gambar langsung via **Kamera Web/HP**, **Unggah File Foto** (JPG, JPEG, PNG ≤ 10 MB), maupun **Gambar Tester** instan dari Test Set.
- **Validasi & Integritas File Ketat:**
  Proteksi otomatis terhadap ukuran file (maksimal 10 MB) dan verifikasi integritas biner gambar sebelum diproses oleh model.
- **Rekomendasi Pemilahan & Edukasi Lingkungan:**
  Menyajikan panduan tempat sampah bersandi warna, estimasi waktu terurai di alam, serta dampak ekologis dari material sampah.
- **Dashboard Evaluasi Model Interaktif:**
  Halaman metrik komprehensif yang menampilkan *Confusion Matrix*, *Classification Report* (Precision, Recall, F1-Score), kurva *Training History*, dan distribusi dataset (`630` foto uji).
- **Asisten AI "Tanya Tara" (Chatbot FAQ):**
  Chatbot terfokus domain sampah & seluruh fitur SORTARA (termasuk *Live Scanning*) dengan dukungan hybrid Gemini API + fallback mesin FAQ TF-IDF lokal beserta guardrail ketat di luar topik.
- **Antarmuka Adaptif & Tema Gelap/Terang:**
  Toggle Dark/Light mode animasi *Expanding Circle* dengan kontras tinggi dan responsif desktop maupun mobile.
- **Production-Ready & Secure:**
  Dilengkapi konfigurasi reverse proxy Nginx, proteksi CSRF, rate limiting anti-DDoS, dan template deployment systemd.

---

## 📂 Struktur Proyek

```text
Sorta Project/
├── assets/                  # Logo, ikon, dan aset visual
├── data/
│   └── dataset_raw/         # Sampel foto dataset 6 kategori
├── deploy/                  # Skrip & konfigurasi deployment VPS
│   ├── nginx_sorta.conf     # Konfigurasi reverse proxy Nginx + WebSocket + Rate Limit
│   ├── setup_vps.sh         # Skrip instalasi otomatis untuk Ubuntu/Debian
│   ├── sorta.service        # Service daemon Systemd
│   └── update_vps.sh        # Skrip update aplikasi & restart service di VPS
├── docs/                    # Dokumentasi teknis, PRD, dan laporan evaluasi
│   ├── EVALUATION_REPORT.md
│   └── PRD.md
├── models/                  # Bobot model terlatih (.keras & .onnx) & pemetaan label
│   ├── evaluation_report.json
│   ├── labels.json
│   ├── sortara_model.keras
│   └── sortara_model.onnx
├── notebooks/               # Eksperimen & pelatihan model MobileNetV2
├── scripts/                 # Skrip dataset, training, ekspor ONNX & branding
│   ├── export_fast_model.py
│   ├── prepare_dataset.py
│   └── train_and_evaluate.py
├── src/sortara/             # Package modul inti (Clean Architecture)
│   ├── chatbot.py           # Mesin chatbot AI "Tanya Tara" & guardrail FAQ
│   ├── config.py            # Konfigurasi konstanta & aturan pemilahan
│   ├── evaluation.py        # Modul evaluasi metrik model
│   ├── live_scanner.py      # Penstabil EMA multi-frame & session Live Scanning
│   ├── predictor.py         # Pipeline inferensi ONNX Runtime 2-view TTA & fallback Keras
│   ├── preprocessor.py      # Normalisasi & pra-pemrosesan citra
│   ├── recommender.py       # Engine pembuat rekomendasi & edukasi
│   └── validator.py         # Validator integritas file unggahan
├── tests/                   # Automated unit test suite (Pytest)
├── .streamlit/
│   ├── config.toml          # Konfigurasi server & tema Streamlit
│   └── secrets.toml.example # Contoh template konfigurasi Gemini API Key
├── pyproject.toml           # Metadata proyek & konfigurasi toolchain
├── requirements.txt         # Daftar pustaka Python dependensi
├── streamlit_app.py         # Titik masuk utama aplikasi web Streamlit
└── README.md
```

---

## 🚀 Panduan Menjalankan Secara Lokal

### Prasyarat
- Python 3.12 atau versi lebih baru
- Git

### 1. Clone Repositori
```bash
git clone https://github.com/Zumivy-iypan/Sortara.git
cd Sortara
```

### 2. Buat dan Aktifkan Virtual Environment
```bash
# Windows
python -m venv .venv
.\.venv\Scripts\activate

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependensi
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Konfigurasi Gemini API (Opsional)
Jika ingin mengaktifkan mode Gemini API pada fitur **Tanya Tara**, salin file contoh secret lalu isi API key Anda:
```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```
*(Tanpa API key pun chatbot **Tanya Tara** tetap berjalan normal menggunakan mesin FAQ TF-IDF lokal).*

### 5. Jalankan Unit Test
Pastikan seluruh modul berfungsi normal:
```bash
pytest
```

### 6. Jalankan Aplikasi Web
```bash
streamlit run streamlit_app.py
```
Aplikasi akan otomatis terbuka di browser pada alamat `http://localhost:8501`.

Untuk pengujian dari HP di jaringan Wi-Fi yang sama, tambahkan flag `--server.address 0.0.0.0` (fitur *Live Scanning* kamera video memerlukan HTTPS/origin aman pada browser HP).

---

## 🧪 Hasil Evaluasi Model

Model MobileNetV2 dilatih dengan *Transfer Learning & Fine-Tuning* pada **4.197 citra** (`700`/kelas, `697` Residu) dan dievaluasi dengan 2-view TTA pada **630 foto Test Set** terpisah:
- **Overall Test Accuracy:** **94,44%** (`595 / 630` tepat) | **Validation Accuracy:** **95,71%**
- **Runtime Inferensi:** **ONNX Runtime** (~`6,16 ms` per prediksi 2-view TTA)
- **Threshold Keyakinan Baku:** 0.60 (prediksi di bawah nilai ini akan menyarankan pengambilan foto ulang yang lebih jelas).
- Rincian metrik per kelas dan confusion matrix dapat dilihat di tab **"Confusion Matrix & Evaluasi"** pada aplikasi atau di [EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md).

---

## 📄 Lisensi

Didistribusikan di bawah lisensi **MIT License**. Lihat file `LICENSE` untuk informasi selengkapnya.

---

<div align="center">
Dibuat dengan ❤️ untuk lingkungan yang lebih bersih dan berkelanjutan.
</div>
