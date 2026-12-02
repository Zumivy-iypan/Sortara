# PRD — SORTARA

## Smart Waste Classification System

**Dokumen:** Product Requirements Document (PRD)  
**Versi:** 2.0 (Final Prototype & Implementation Review)  
**Status:** Disetujui & Diimplementasikan Penuh  
**Tim Pengembang:** Adit (Aditya Rafaul - AI/Data Engineering) & Irfan Dwiki (Web Application & UI/UX Integration)  
**Tanggal Rilis Terakhir:** 28 Oktober 2026 (Diperbarui: 26 November 2026)  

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
  - *Opsi Alternatif Kanan:* Pilihan gambar tester siap pakai dari 225 data uji asli untuk demonstrasi instan.
- **Rekomendasi Aksi & Edukasi Lingkungan (Step 3):** Tidak hanya memberikan label kategori, sistem menampilkan panduan warna tong sampah nasional, langkah pembersihan material, ide pemanfaatan ulang (*upcycling*), serta estimasi waktu terurai di alam dan bahaya jika dibuang sembarangan.
- **Penyajian Ramah Pengguna:** Antarmuka menyederhanakan metrik kecerdasan buatan menjadi bahasa edukasi yang lugas tanpa membingungkan pengguna awam.

---

## 3. Cakupan Sistem & Batasan Operasional

### 3.1 Termasuk dalam Rilis (In-Scope)
- **Klasifikasi Citra Objek Tunggal:** Analisis terhadap 1 objek dominan dalam bingkai foto berukuran input $224 \times 224$ piksel RGB.
- **Dukungan 6 Kelas Sampah:** Model `sortara_model.keras` terkalibrasi pada 1.500 citra tervalidasi.
- **Antarmuka 4 Halaman Navigasi:**
  1. `Klasifikasi foto` (*Core Workspace Workflow*)
  2. `Cakupan 6 kategori & tong` (Katalog visual 6 kategori + ilustrasi tong berwarna SVG dinamis)
  3. `Confusion Matrix & Evaluasi` (Visualisasi evaluasi model pada 225 citra uji independen)
  4. `Tentang & Spesifikasi Model` (Penjelasan arsitektur AI, dataset, dan cara kerja sistem yang mudah dipahami)
- **Fitur UI/UX Khusus:**
  - *Theme Toggle (Dark/Light Mode)* di sebelah logo SORTARA dengan animasi *Expanding Circle Transition*.
  - *Auto Scroll-to-Top* instan setiap berpindah antarhalaman.
  - Penyesuaian kontras tinggi pada seluruh tombol dan *selectbox* di mode gelap.
  - Kompatibilitas tampilan multi-device (*responsive breakpoint* 1024px, 768px, 480px).
- **Guardrail Keamanan & Kualitas:**
  - Penolakan format tidak valid / korup.
  - Ambang keyakinan dinamis (default 60%) yang meminta pengguna memotret ulang jika foto buram atau ragu (*Low Confidence Guardrail*).

### 3.2 Di Luar Cakupan (Out-of-Scope)
- Deteksi banyak objek (*multi-object bounding box detection*) dalam satu frame foto.
- Segmentasi semantik / per-piksel (*instance segmentation*).
- Pemilahan mekanis / aktuator pembuang fisik.
- Penyimpanan riwayat foto di server (menjaga privasi penuh pengguna; foto diproses *in-memory*).
- Fitur ekspor/unduh laporan (*downloadable report feature #6* ditiadakan atas arahan perancangan).

---

## 4. Persyaratan Fungsional (Functional Requirements)

| ID | Kategori | Deskripsi Kebutuhan | Status |
|:---|:---|:---|:---:|
| **FR-01** | Branding & Info | Menampilkan nama **SORTARA**, logo resmi SVG geometris, tagline, serta ringkasan fungsi aplikasi. | Terpenuhi |
| **FR-02** | Input Berkas | Menerima berkas gambar JPG, JPEG, dan PNG hingga ukuran maksimum 10 MB. | Terpenuhi |
| **FR-03** | Validasi Berkas | Menolak berkas korup, ekstensi salah, atau melebihi batas ukuran dengan pesan kesalahan yang jelas. | Terpenuhi |
| **FR-04** | Smart Camera | Menyediakan pengambilan foto kamera terintegrasi dengan tombol tunggal *“Buka Kamera”* yang mendukung WebRTC PC (auto-pilih USB Camera) dan kamera belakang smartphone over HTTP/IP. | Terpenuhi |
| **FR-05** | Gambar Tester | Menyediakan pemilih kategori dari 225 sampel data uji untuk pengujian instan tanpa perlu mengunggah file. | Terpenuhi |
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

---

## 5. Arsitektur Teknis & Spesifikasi AI

### 5.1 Arsitektur Model AI (MobileNetV2 Transfer Learning)
- **Backbone Ekstraktor Fitur:** MobileNetV2 pretrained pada ImageNet (bobot awal beku pada fase 1).
- **Ukuran Input Tensor:** $(1, 224, 224, 3)$ dengan normalisasi rentang $[-1.0, 1.0]$.
- **Classification Head Terkustomisasi:**
  - `GlobalAveragePooling2D()`
  - `BatchNormalization()`
  - `Dropout(0.30)`
  - `Dense(128, activation='relu')`
  - `Dropout(0.20)`
  - `Dense(6, activation='softmax')`
- **Strategi Pelatihan Dua Tahap:**
  - *Tahap 1 (Feature Extraction):* 6 Epoch, Adam Optimizer ($lr = 1\times 10^{-3}$), base model dibekukan.
  - *Tahap 2 (Fine-Tuning):* 4 Epoch, Adam Optimizer ($lr = 1\times 10^{-4}$), 25 layer teratas MobileNetV2 dibuka.
- **Fungsi Loss & Callback:** Categorical Crossentropy, `EarlyStopping(patience=3, restore_best_weights=True)`, `ReduceLROnPlateau(factor=0.2, patience=2)`.

### 5.2 Ringkasan Dataset & Evaluasi Uji Nyata
Total dataset terdiri atas **1.500 citra** (seimbang 250 citra per kelas) dengan pembagian terstratifikasi ($seed = 42$):
- **Training Set (70%):** 1.050 citra
- **Validation Set (15%):** 225 citra
- **Test Set Terpisah (15%):** 225 citra (tidak pernah digunakan saat pelatihan)

#### Hasil Evaluasi pada Test Set (225 Citra Independen)
- **Overall Test Accuracy:** **92.44%** (208 dari 225 sampel diprediksi tepat)
- **Metrik Per-Kelas:**
  - **Kaca:** Precision $100.0\%$, Recall $72.97\%$, F1-Score $84.38\%$
  - **Kertas:** Precision $97.30\%$, Recall $97.30\%$, F1-Score $97.30\%$
  - **Logam:** Precision $83.72\%$, Recall $94.74\%$, F1-Score $88.89\%$
  - **Organik:** Precision $95.00\%$, Recall $100.0\%$, F1-Score $97.44\%$
  - **Plastik:** Precision $85.71\%$, Recall $94.74\%$, F1-Score $90.00\%$
  - **Residu:** Precision $97.22\%$, Recall $94.59\%$, F1-Score $95.89\%$

---

## 6. Persyaratan Non-Fungsional (Non-Functional Requirements)

1. **Kecepatan Inferensi:** Waktu pemrosesan citra dari penekanan tombol hingga hasil muncul adalah $< 1.8$ detik pada CPU standar komputer jinjing.
2. **Responsivitas Perangkat:** Antarmuka adaptif penuh tanpa *overflow* horizontal pada layar ponsel ($\le 480\text{px}$), tablet ($\le 768\text{px}$ / $1024\text{px}$), dan monitor desktop.
3. **Aksesibilitas & Kontras:** Rasio kontras teks terhadap latar belakang di mode gelap dan mode terang memenuhi standar WCAG 2.1 AA (tidak ada teks pudar atau tak terbaca saat efek *hover* tombol aktif).
4. **Privasi & Keamanan:** Tidak ada data citra pengguna yang disimpan permanen ke disk server atau dikirimkan ke cloud pihak ketiga; seluruh pemrosesan berlangsung lokal di memori sesi Python berjalan.
5. **Kualitas Kode:** Seluruh kode Python diuji menggunakan Pytest (100% lulus uji unit/integrasi) dan divalidasi dengan linter Ruff tanpa peringatan error.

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
.\.venv\Scripts\streamlit run streamlit_app.py --server.port 8501
```
- Akses Lokal: `http://localhost:8501`
- Akses Ponsel (Wi-Fi sama): `http://<IP-Komputer>:8501` (misal: `http://192.168.100.84:8501`)

### Mematikan Server
- **Melalui Terminal Aktif:** Tekan `Ctrl + C`, lalu ketik `Y` dan tekan `Enter`.
- **Melalui Perintah PowerShell (Paksa):**
```powershell
Get-NetTCPConnection -LocalPort 8501 -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }
```
