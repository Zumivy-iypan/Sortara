# Laporan Dataset, Pelatihan, dan Evaluasi Model AI — SORTARA

## 1. Ringkasan Dataset & Pembagian Data (Bagian 9.2 PRD)
- **Sumber Dataset:** Kurasi dari *Garbage Classification Dataset* (Mostafa Mohamed / Kaggle) yang dipetakan ke 6 kategori SORTARA.
- **Total Gambar Valid (Bebas Duplikat & Corrupt):** `4197` gambar (`{'Kaca': 700, 'Kertas': 700, 'Logam': 700, 'Organik': 700, 'Plastik': 700, 'Residu': 697}`).
- **Pembagian Stratified (70% / 15% / 15%):**
  - **Training Set (70%):** `2937` gambar
  - **Validation Set (15%):** `630` gambar
  - **Testing Set (15%):** `630` gambar (tidak pernah digunakan saat training maupun pemilihan model)

## 2. Arsitektur & Konfigurasi Training (Bagian 9.1 & 9.3 PRD)
- **Base Model:** `MobileNetV2` (`weights='imagenet'`, `include_top=False`, input `224×224×3` dengan normalisasi `[-1.0, 1.0]`).
- **Classification Head:** `GlobalAveragePooling2D` -> `Dropout(0.30)` -> `Dense(192, activation='swish')` -> `BatchNormalization` -> `Dropout(0.25)` -> `Dense(6, activation='softmax')`.
- **Tahap Pelatihan:** 6 epoch *feature extraction* (`lr=1e-3`) + hingga 12 epoch *fine-tuning* 55 layer teratas (`lr=8e-5`, BN *frozen*, *label smoothing* `0.05`).

## 3. Hasil Evaluasi pada Test Set Terpisah (Bagian 9.4 PRD)
- **Overall Test Accuracy:** **94.44%** (`0.9444`)

### Metrik Per Kelas (Precision, Recall, F1-Score)
| Kategori | Precision | Recall | F1-Score | Jumlah Sampel Uji (Support) |
|---|---:|---:|---:|---:|
| **Kaca** | 91.18% | 88.57% | 89.86% | 105 |
| **Kertas** | 97.98% | 92.38% | 95.10% | 105 |
| **Logam** | 88.70% | 97.14% | 92.73% | 105 |
| **Organik** | 97.22% | 100.00% | 98.59% | 105 |
| **Plastik** | 93.14% | 90.48% | 91.79% | 105 |
| **Residu** | 99.04% | 98.10% | 98.56% | 105 |

### Analisis Ambang Keyakinan (Validation Set)
- Rata-rata skor keyakinan saat prediksi **Benar**: `92.39%`
- Rata-rata skor keyakinan saat prediksi **Salah**: `57.14%`
- Ambang keyakinan (*Confidence Threshold*) yang ditetapkan pada aplikasi: **`60%` (`0.60`)**.

### Contoh Prediksi Benar pada Test Set
- `logam_0222.jpg` -> Label Asli: **Logam** | Prediksi: **Logam** (Keyakinan: `98.4%`)
- `kaca_0028.jpg` -> Label Asli: **Kaca** | Prediksi: **Kaca** (Keyakinan: `97.2%`)
- `kertas_0690.jpg` -> Label Asli: **Kertas** | Prediksi: **Kertas** (Keyakinan: `99.5%`)
- `plastik_0218.jpg` -> Label Asli: **Plastik** | Prediksi: **Plastik** (Keyakinan: `78.2%`)
- `logam_0340.jpg` -> Label Asli: **Logam** | Prediksi: **Logam** (Keyakinan: `71.4%`)

### Contoh Prediksi Salah (Misclassified) pada Test Set
- `kaca_0455.jpg` -> Label Asli: **Kaca** | Prediksi: **Organik** (Keyakinan: `59.3%`)
- `logam_0160.jpg` -> Label Asli: **Logam** | Prediksi: **Kaca** (Keyakinan: `84.7%`)
- `plastik_0284.jpg` -> Label Asli: **Plastik** | Prediksi: **Kaca** (Keyakinan: `62.8%`)
- `kaca_0144.jpg` -> Label Asli: **Kaca** | Prediksi: **Logam** (Keyakinan: `71.7%`)
- `plastik_0086.jpg` -> Label Asli: **Plastik** | Prediksi: **Logam** (Keyakinan: `80.7%`)

## 4. Keterbatasan Dataset dan Kemungkinan Bias
1. **Kemiripan Visual Material Transparan/Mengilap:** Botol kaca bening dan botol plastik PET bening memiliki fitur pantulan cahaya yang mirip sehingga sesekali dapat tertukar pada sudut pengambilan tertentu.
2. **Kondisi Pencahayaan & Latar Belakang:** Gambar dengan satu objek dominan dan pencahayaan merata menghasilkan skor keyakinan yang jauh lebih akurat dibandingkan foto dengan latar belakang yang ramai.
3. **Kategori Residu yang Beragam:** Kelas `Residu` mencakup berbagai benda komposit yang tidak seragam secara bentuk, sehingga variasi intra-kelasnya lebih tinggi dibandingkan kelas seperti `Kaca` atau `Logam`.
