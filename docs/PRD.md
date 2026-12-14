# PRD — SORTARA

## Smart Waste Classification System

**Dokumen:** Product Requirements Document (PRD)  
**Versi:** 2.2 (Live Scanning Smart Mirror, Guardrail Bukan Sampah <20%, ONNX Runtime & Tanya Tara)  
**Status:** Disetujui & Diimplementasikan Penuh  
**Tim Pengembang:** Adit (Aditya Rafaul - AI/Data Engineering) & Irfan Dwiki (Web Application & UI/UX Integration)  
**Tanggal Rilis Terakhir:** 28 Oktober 2026 (Diperbarui: 14 Desember 2026)  

---

## 1. Ringkasan Eksekutif Produk

**SORTARA** (*“Sort Smarter. Waste Better.”*) adalah sistem klasifikasi sampah cerdas berbasis web yang dirancang untuk membantu masyarakat, pelajar, dan rumah tangga memilah sampah secara tepat hanya dengan mengambil atau mengunggah satu foto objek sampah.

Sistem memanfaatkan model Computer Vision berbasis Convolutional Neural Network (**MobileNetV2**) dengan teknik *Transfer Learning* dan *Fine-Tuning* dua tahap yang dioptimalkan untuk membedakan **6 kategori sampah nasional** di Indonesia:
1. **Plastik** (Wadah, botol plastik) $\rightarrow$ *Tong Sampah Kuning*
2. **Kertas** (Kardus, koran, kertas karton) $\rightarrow$ *Tong Sampah Biru*
3. **Kaca** (Pecahan botol kaca, stoples) $\rightarrow$ *Tong Sampah Abu-abu / Khusus*
4. **Logam** (Kaleng aluminium, besi, tutup kaleng) $\rightarrow$ *Tong Sampah Kuning*
5. **Organik** (Sisa makanan, kulit buah, dedaunan) $\rightarrow$ *Tong Sampah Hijau*
6. **Residu** (Popok, tisu bekas, puntung rokok, material komposit) $\rightarrow$ *Tong Sampah Abu-abu*

Aplikasi web dibangun di atas **Streamlit** dengan *Custom Component v2 (CCv2)* interaktif, menghadirkan antarmuka responsif lintas perangkat (Desktop, Tablet, Mobile) dengan dukungan kamera *native* WebRTC/HTML5, tema gelap/terang interaktif dengan transisi *Expanding Circle*, serta halaman analitik evaluasi model yang transparan.

---

## 2. Masalah & Solusi yang Ditawarkan

### 2.1 Latar Belakang Masalah
1. **Kebingungan Kategori Tong Sampah:** Masyarakat sering keliru menempatkan sampah karena kurangnya panduan visual instan di tempat sampah fasilitas publik maupun rumah tangga.
2. **Kontaminasi Bahan Daur Ulang:** Pencampuran sampah organik dan residu pada material bernilai daur ulang (kertas, plastik, logam) menurunkan nilai daur ulang material tersebut secara drastis.
3. **Aplikasi Rumit & Terlalu Teknis:** Banyak aplikasi pemilah sampah memerlukan proses registrasi akun, konfigurasi izin perangkat yang rumit, atau menyajikan istilah teknis yang sulit dipahami oleh masyarakat awam.

### 2.2 Solusi SORTARA
- **Akses Instan Tanpa Akun:** Pengguna dapat langsung membuka web melalui browser laptop maupun smartphone (termasuk akses jaringan lokal Wi-Fi) dan langsung memotret sampah.
- **Tiga Metode Masukan Fleksibel (Step 1):** 
  - *Opsi Utama:* Kamera langsung dengan tombol tunggal *“Buka Kamera”* yang cerdas mendeteksi perangkat (WebRTC kamera fisik pada PC dan HTML5 Environment Camera pada HP).
  - *Opsi Alternatif Kiri:* Unggah berkas gambar (JPG, JPEG, PNG $\le$ 10 MB).
  - *Opsi Alternatif Kanan:* Pilihan gambar tester siap pakai dari 630 data uji asli untuk demonstrasi instan.
- **Rekomendasi Aksi & Edukasi Lingkungan (Step 3):** Tidak hanya memberikan label kategori, sistem menampilkan panduan warna tong sampah nasional, langkah pembersihan material, ide pemanfaatan ulang (*upcycling*), serta estimasi waktu terurai di alam dan bahaya jika dibuang sembarangan.
- **Penyajian Ramah Pengguna:** Antarmuka menyederhanakan metrik kecerdasan buatan menjadi bahasa edukasi yang lugas tanpa membingungkan pengguna awam.

---

## 3. Cakupan Sistem & Batasan Operasional

### 3.1 Termasuk dalam Rilis (In-Scope)
- **Live Scanning Real-Time (Fitur Unggulan):** Pelacakan benda sampah di depan kamera dengan **Smart Mirror** (kamera depan PC/HP cermin natural, kamera belakang mobile normal tanpa mirror) dan kotak AR bergerak (MediaPipe `ObjectDetector efficientdet_lite2` + `FaceDetector` + `HandLandmarker` yang mengabaikan manusia serta barang latar/pameran pada tampilan awal bersih), potongan persegi 1:1, smoothing EMA multi-frame (`src/sortara/live_scanner.py`) dengan deteksi otomatis **Bukan Sampah** bila objek yang sama dipindai berulang (`>= 4` frame) dengan keyakinan `< 20%`, serta kartu hasil instan lengkap dengan pintasan ke *Tanya Tara*.
- **Klasifikasi Citra Objek Tunggal:** Analisis terhadap 1 objek dominan dalam bingkai foto berukuran input $224 \times 224$ piksel RGB.
- **Dukungan 6 Kelas Sampah:** Model `sortara_model.keras` & akselerasi **ONNX Runtime** (`sortara_model.onnx`, ~6,16 ms per prediksi *2-view TTA*) terkalibrasi pada **4.197 citra** tervalidasi.
- **Antarmuka 6 Halaman Navigasi:**
  1. `Live Scanning` (*Real-Time Front Camera Waste Scanner* — menu teratas *Workspace*)
  2. `Klasifikasi foto` (*Core 3-Option Workspace Workflow*: Buka Kamera, Unggah File, Gambar Tester)
  3. `Cakupan 6 kategori & tong` (Katalog visual 6 kategori + ilustrasi tong berwarna SVG dinamis)
  4. `Tanya Tara` (Asisten AI FAQ & pemilahan sampah berbasis hybrid Gemini API + TF-IDF lokal dengan guardrail ketat)
  5. `Confusion Matrix & Evaluasi` (Visualisasi evaluasi model pada **630 citra uji independen**)
  6. `Tentang & Spesifikasi Model` (Penjelasan arsitektur AI, dataset, dan cara kerja sistem yang mudah dipahami)
- **Fitur UI/UX Khusus & Performa:**
  - *Theme Toggle (Dark/Light Mode)* di sebelah logo SORTARA dengan animasi *Expanding Circle Transition*.
  - *Auto Scroll-to-Top* instan setiap berpindah antarhalaman.
  - Penyesuaian kontras tinggi pada seluruh tombol, *pills*, chat input, dan *selectbox* di mode gelap.
  - Kompatibilitas tampilan multi-device (*responsive breakpoint* 1024px, 768px, 480px).
  - *Lazy Loading* modul berat (`~0,6 detik` *cold render* awal) & caching SVG/laporan evaluasi.
- **Guardrail Keamanan & Kualitas:**
  - Penolakan format tidak valid / korup dan isolasi konteks chatbot *Tanya Tara* (`[OUT_OF_SCOPE]` & word-boundary domain guard).
  - Ambang keyakinan dinamis (default 60%) yang meminta pengguna memotret ulang jika foto buram atau ragu (*Low Confidence Guardrail*).

### 3.2 Di Luar Cakupan (Out-of-Scope)
- Pemilahan mekanis / aktuator pembuang fisik.
- Penyimpanan riwayat foto maupun video *stream* pengguna di server (seluruh pemrosesan berlangsung *in-memory* tanpa menyimpan ke disk).
- Fitur ekspor/unduh laporan (*downloadable report feature #6* ditiadakan atas arahan perancangan).

---

## 4. Persyaratan Fungsional (Functional Requirements)

| ID | Kategori | Deskripsi Kebutuhan | Status |
|:---|:---|:---|:---:|
| **FR-01** | Branding & Info | Menampilkan nama **SORTARA**, logo resmi SVG geometris, tagline, serta ringkasan fungsi aplikasi. | Terpenuhi |
| **FR-02** | Input Berkas | Menerima berkas gambar JPG, JPEG, dan PNG hingga ukuran maksimum 10 MB. | Terpenuhi |
| **FR-03** | Validasi Berkas | Menolak berkas korup, ekstensi salah, atau melebihi batas ukuran dengan pesan kesalahan yang jelas. | Terpenuhi |
| **FR-04** | Smart Camera | Menyediakan pengambilan foto kamera terintegrasi dengan tombol tunggal *“Buka Kamera”* yang mendukung WebRTC PC (auto-pilih USB Camera) dan kamera belakang smartphone over HTTP/IP. | Terpenuhi |
| **FR-05** | Gambar Tester | Menyediakan pemilih kategori dari 630 sampel data uji untuk pengujian instan tanpa perlu mengunggah file. | Terpenuhi |
| **FR-06** | Pratinjau Citra | Menampilkan pratinjau citra terpilih di kartu kanvas kerja sebelum proses inferensi dijalankan. | Terpenuhi |
| **FR-07** | Preprocessing AI | Mengonversi kanal RGBA ke RGB, mengubah resolusi ke $224 \times 224$, dan normalisasi nilai piksel $[-1.0, 1.0]$. | Terpenuhi |
| **FR-08** | Inferensi Model | Melakukan inferensi model MobileNetV2 dan mengeluarkan probabilitas untuk 6 kelas klasifikasi. | Terpenuhi |
| **FR-09** | Rekomendasi Tong | Menampilkan rekomendasi warna tong sampah nasional, langkah persiapan, ide daur ulang, waktu dekomposisi, dan bahaya lingkungan. | Terpenuhi |
| **FR-10** | Guardrail Keyakinan | Menampilkan pesan peringatan saran foto ulang jika skor keyakinan tertinggi di bawah ambang batas (default 60%). | Terpenuhi |
| **FR-11** | Reset Sesi | Tombol *“Coba foto lain”* yang mereset status prediksi dan kanvas kerja untuk analisis berikutnya. | Terpenuhi |
| **FR-12** | Navigasi Multi-Halaman | Sidebar navigasi untuk berpindah antara Workspace, Halaman 6 Kategori, Halaman Evaluasi, dan Halaman Tentang Model. | Terpenuhi |
| **FR-13** | Dark / Light Mode | Tombol switch tema di samping logo SORTARA dengan animasi lingkaran membesar (*Expanding Circle*) yang mulus. | Terpenuhi |
| **FR-14** | Auto Scroll-to-Top | Otomatis menggulirkan viewport ke paling atas setiap pengguna berganti halaman. | Terpenuhi |
| **FR-15** | Ambang Keyakinan | Slider pengaturan ambang keyakinan minimum (30% - 90%) pada sidebar. | Terpenuhi |
| **FR-16** | Live Scanning | Kamera otomatis (Smart Mirror: kamera depan mirror, kamera belakang mobile non-mirror) dengan pelacakan AR bergerak yang mengabaikan manusia/barang latar pada kondisi awal bersih, crop persegi 1:1, smoothing EMA, status **Bukan Sampah** otomatis bila objek berulang `< 20%`, dan hasil langsung di bawah kamera. | Terpenuhi |
| **FR-17** | Tanya Tara AI FAQ | Asisten chatbot persona santai (Gemini API + fallback TF-IDF lokal) dengan guardrail konteks ketat seputar sampah & fitur SORTARA termasuk *Live Scanning*. | Terpenuhi |

---

## 5. Arsitektur Teknis & Spesifikasi AI

### 5.1 Arsitektur Model AI (MobileNetV2 Transfer Learning + ONNX Runtime)
- **Backbone Ekstraktor Fitur:** MobileNetV2 pretrained pada ImageNet.
- **Ukuran Input Tensor:** $(1, 224, 224, 3)$ dengan normalisasi rentang $[-1.0, 1.0]$.
- **Classification Head Terkustomisasi:**
  - `GlobalAveragePooling2D()`
  - `Dropout(0.30)`
  - `Dense(192, activation='swish')`
  - `BatchNormalization()`
  - `Dropout(0.25)`
  - `Dense(6, activation='softmax')`
- **Strategi Pelatihan & Akselerasi:**
  - *Tahap 1 (Feature Extraction):* hingga 6 Epoch, Adam ($lr = 1\times 10^{-3}$), base model dibekukan, augmentasi kondisi webcam.
  - *Tahap 2 (Fine-Tuning & Low-LR Polish):* hingga 12 Epoch ($lr = 8\times 10^{-5}$, top 55 layer) dilanjutkan *low-LR polish* ($lr = 2.5\times 10^{-5}$, top 75 layer, seluruh layer `BatchNormalization` dibekukan), *label smoothing* `0.05`.
  - *Runtime Produksi:* Model diekspor ke `models/sortara_model.onnx` (paritas $1.97\times 10^{-6}$) dan dijalankan dengan **ONNX Runtime + batched 2-view Test-Time Augmentation** (`~6,16 ms` per prediksi CPU).

### 5.2 Ringkasan Dataset & Evaluasi Uji Nyata
Total dataset terdiri atas **4.197 citra valid bebas duplikat** (`700` per kelas kecuali `Residu` `697`) dengan pembagian terstratifikasi ($seed = 42$):
- **Training Set (70%):** 2.937 citra
- **Validation Set (15%):** 630 citra (Validation Accuracy **95,71%**)
- **Test Set Terpisah (15%):** 630 citra (`105` per kelas, tidak pernah digunakan saat pelatihan)

#### Hasil Evaluasi pada Test Set (630 Citra Independen, 2-View TTA)
- **Overall Test Accuracy:** **94,44%** (`595` dari `630` sampel diprediksi tepat)
- **Metrik Per-Kelas:**
  - **Kaca:** Precision $91,18\%$, Recall $88,57\%$, F1-Score $89,86\%$
  - **Kertas:** Precision $97,98\%$, Recall $92,38\%$, F1-Score $95,10\%$
  - **Logam:** Precision $88,70\%$, Recall $97,14\%$, F1-Score $92,73\%$
  - **Organik:** Precision $97,22\%$, Recall $100,0\%$, F1-Score $98,59\%$
  - **Plastik:** Precision $93,14\%$, Recall $90,48\%$, F1-Score $91,79\%$
  - **Residu:** Precision $99,04\%$, Recall $98,10\%$, F1-Score $98,56\%$

---

## 6. Persyaratan Non-Fungsional (Non-Functional Requirements)

1. **Kecepatan Inferensi:** Waktu pemrosesan citra dari penekanan tombol hingga hasil muncul adalah $< 1.8$ detik pada CPU standar komputer jinjing.
2. **Responsivitas Perangkat:** Antarmuka adaptif penuh tanpa *overflow* horizontal pada layar ponsel ($\le 480\text{px}$), tablet ($\le 768\text{px}$ / $1024\text{px}$), dan monitor desktop.
3. **Aksesibilitas & Kontras:** Rasio kontras teks terhadap latar belakang di mode gelap dan mode terang memenuhi standar WCAG 2.1 AA (tidak ada teks pudar atau tak terbaca saat efek *hover* tombol aktif).
4. **Privasi & Keamanan:** Tidak ada data citra pengguna yang disimpan permanen ke disk server atau dikirimkan ke cloud pihak ketiga; seluruh pemrosesan berlangsung lokal di memori sesi Python berjalan.
5. **Kualitas Kode:** Seluruh kode Python diuji menggunakan Pytest (70 pengujian otomatis lulus 100%) dan divalidasi dengan linter Ruff tanpa peringatan error.

---

## 7. Pembagian Tanggung Jawab Tim

- **Aditya Rafaul (Adit) — AI & Data Engineering:**
  - Kurasi, pembersihan, dan pemetaan seimbang dataset 6 kategori.
  - Pipeline augmentasi citra dan skrip pelatihan dua tahap MobileNetV2.
  - Evaluasi metrik kuantitatif (Confusion Matrix, Precision/Recall, analisis ambang keyakinan).
- **Irfan Dwiki (Irfan) — Web Application, Integration & UI/UX:**
  - Perancangan tata letak web modern Streamlit dengan komponen Custom Component v2 (CCv2).
  - Implementasi kamera pintar lintas platform (Desktop & Mobile over local IP).
  - Perancangan transisi mode gelap/terang animasi lingkaran (*Expanding Circle*), ilustrasi SVG tong sampah, dan sistem auto scroll-to-top.
  - Integrasi modul validator, model prediktor, dan generator rekomendasi.

---

## 8. Panduan Pengoperasian Server Lokal

### Menyalakan Server
Buka terminal pada direktori proyek (`d:\Antigravity\Sorta Project`), lalu jalankan:
```powershell
.\.venv\Scripts\streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port 8501
```
- Akses Lokal: `http://localhost:8501`
- Akses Ponsel (Wi-Fi sama): `http://<IP-Komputer>:8501` (untuk fitur *Live Scanning* kamera video di HP diperlukan HTTPS/origin aman pada browser)

### Mematikan Server
- **Melalui Terminal Aktif:** Tekan `Ctrl + C`, lalu ketik `Y` dan tekan `Enter`.
- **Melalui Perintah PowerShell (Paksa):**
```powershell
Get-NetTCPConnection -LocalPort 8501 -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }
```
