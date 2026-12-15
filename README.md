# 🌿 Pemantauan Perubahan Tutupan Mangrove Teluk Kendari (2017–2026)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard%20%26%20Live%20Inference-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-SVM%20(RBF)%20%2B%20GLCM-F7931E?logo=scikitlearn&logoColor=white)
![Sentinel-2](https://img.shields.io/badge/Dataset-Copernicus%20Sentinel--2%20L2A%20(10m)-008080)

Streamlit: https://pemantauan-mangrove-kendari.streamlit.app/

Repositori ini berisi kode sumber aplikasi interaktif **Streamlit**, model *machine learning* terlatih (*pre-trained model*), serta seluruh dataset rekapitulasi hasil penelitian:

> **"Analisis Perubahan Mangrove Menggunakan SVM dengan Ekstraksi Tekstur GLCM pada Sentinel-2 Multitemporal"**  
> *Studi Kasus: Kawasan Pesisir dan Muara Teluk Kendari, Kota Kendari, Sulawesi Tenggara (2017–2026)*  
> **Kelompok 13 — Program Studi Ilmu Komputer, Universitas Halu Oleo**
---

## 📋 Daftar Isi
1. [Latar Belakang & Inti Penelitian](#-latar-belakang--inti-penelitian)
2. [Penjelasan Dataset & Karakteristik Spektral](#-penjelasan-dataset--karakteristik-spektral)
3. [Tahapan Pemrosesan & Cara Kerja Pipeline](#-tahapan-pemrosesan--cara-kerja-pipeline)
4. [Ringkasan Hasil Utama Penelitian](#-ringkasan-hasil-utama-penelitian)
5. [Penjelasan Lengkap Setiap File & Folder](#-penjelasan-lengkap-setiap-file--folder)
6. [Panduan Instalasi & Demo Aplikasi (Lokal & Online)](#-panduan-instalasi--demo-aplikasi-lokal--online)
7. [Kredit Data & Referensi](#-kredit-data--referensi)

---

## 🎯 Latar Belakang & Inti Penelitian

Ekosistem mangrove di pesisir dan muara **Teluk Kendari** berfungsi sebagai benteng alami penahan abrasi, peredam gelombang pasang, sekaligus penyangga ekologi pesisir perkotaan. Namun, pemetaan tutupan mangrove berbasis citra satelit sering mengalami kesalahan klasifikasi (*false positive*) akibat **kemiripan reflektan spektral** antara kanopi mangrove dengan vegetasi darat non-mangrove (kebun campuran, semak pesisir, dan vegetasi reklamasi).

Penelitian ini membangun *pipeline* Pengolahan Citra Digital (PCD) dan *Machine Learning* terpadu pada deret waktu **10 tahun citra Sentinel-2 Level-2A (2017–2026)** dengan **4 kontribusi utama**:
1. **Penapisan Derau Adaptif Penjaga Tepi (*Edge-Preserving Denoising*):** Membandingkan filter *Gaussian*, *Median*, dan *Bilateral*, di mana **Filter Bilateral `(5, 0.1, 3)`** terbukti terbaik meredam derau sekaligus mempertahankan ketajaman batas antara kanopi mangrove dan petak tambak (`PSNR = 35,59 dB`; `SSIM = 0,954`).
2. **Segmentasi Kandidat Pesisir Otomatis:** Menggabungkan masker badan air **MNDWI (`> 0`)**, pembatasan zona penyangga pesisir **`≤ 300 m`**, ambang kehijauan **NDVI-Otsu terkunci** (`T* = 0,518` dari tahun acuan 2020), penyempurnaan morfologi (*opening–closing* + eliminasi fragmen `< 2 ha`), dan ekstraksi kontur tepi **Canny**.
3. **Klasifikasi Hibrida Spektral–Tekstur (SVM–GLCM):** Mengintegrasikan **11 ciri spektral/ruang warna** dengan **4 fitur tekstur *Gray-Level Co-occurrence Matrix* (GLCM)** kanal inframerah dekat (`B08`) menggunakan **Support Vector Machine (kernel RBF)** untuk memisahkan mangrove sejati dari vegetasi darat.
4. **Evaluasi Tren Jangka Panjang Terkalibrasi Ketidakpastian:** Membandingkan perubahan luas bersih 10 tahun terhadap **indikator derau empiris (`35,23 ha`)** dan regresi tren linear agar variasi pasang-surut/musiman tidak salah ditafsirkan sebagai deforestasi permanen.

---

## 🛰️ Penjelasan Dataset & Karakteristik Spektral

### 1. Citra Satelit Utama (Copernicus Sentinel-2 Level-2A)
* **Sumber & Tingkat Produk:** European Space Agency (ESA) melalui *Copernicus Data Space Ecosystem*, produk **Level-2A** (*Surface Reflectance* / *Bottom-of-Atmosphere* yang telah terkoreksi atmosfer).
* **Cakupan Spasial & Proyeksi:** Kawasan pesisir dan muara Teluk Kendari, diproyeksikan ulang ke sistem koordinat **WGS 84 / UTM Zona 51S (`EPSG:32751`)** dengan grid seragam **10 × 10 meter** (`1 piksel = 100 m² = 0,01 ha`).
* **Cakupan Temporal (2017–2026):** 10 tahun pengamatan multitemporal yang memprioritaskan musim kemarau (**bulan inti Agustus–September**) guna meminimalkan tutupan awan dan gangguan pasang-surut, dilengkapi **bulan cadangan (Juli/Oktober)** pada tahun yang berawan tinggi (seperti 2022 dan 2025).
* **Pita Spektral & Lapisan yang Digunakan:**

| Pita / Layer | Nama Spektral | Panjang Gelombang | Resolusi Asli | Fungsi dalam Pipeline |
| :--- | :--- | :---: | :---: | :--- |
| **`B02`** | *Blue* (Biru) | 490 nm | 10 m | Komposit warna asli (RGB) & transformasi ruang warna HSV |
| **`B03`** | *Green* (Hijau) | 560 nm | 10 m | Komposit RGB, perhitungan indeks air **MNDWI** & **NDWI**, dan HSV |
| **`B04`** | *Red* (Merah) | 665 nm | 10 m | Komposit RGB, perhitungan indeks vegetasi **NDVI**, dan HSV |
| **`B08`** | *NIR* (Inframerah Dekat) | 842 nm | 10 m | Perhitungan **NDVI**, **NDWI**, dan ekstraksi **4 tekstur GLCM** |
| **`B11`** | *SWIR-1* (Inframerah Gelombang Pendek 1) | 1610 nm | 20 m → 10 m | Masker air **MNDWI** & ciri pembeda utama kelembapan kanopi |
| **`B12`** | *SWIR-2* (Inframerah Gelombang Pendek 2) | 2190 nm | 20 m → 10 m | Ciri pembeda spektral terkuat kedua (sensitif kadar air daun/substrat) |
| **`SCL`** | *Scene Classification Layer* | Peta Kelas (0–11) | 20 m → 10 m | Deteksi & penghapusan otomatis awan tebal, *cirrus*, dan bayangan awan |

> *Catatan teknis:* Pita `B05` (*Red Edge 1*, 20 m) tidak diwajibkan pada model final karena hasil seleksi fitur (Skor Fisher) menunjukkan kombinasi pita `B02–B04`, `B08` (10 m), dan `B11–B12` (SWIR) sudah memberikan daya pisah optimal dengan akurasi **98,1%**.

### 2. Data Rujukan & Validasi Eksternal
* **Data Latih & Validasi Silang Blok Spasial:** Sampel piksel berlabel (*Mangrove Sejati* vs. *Vegetasi Darat Non-Mangrove*) pada citra acuan tahun **2020** yang dibagi ke dalam blok spasial berukuran **`150 × 150` piksel (`1,5 × 1,5 km`)** untuk mencegah kebocoran data (*spatial autocorrelation leakage*) saat evaluasi.
* **Global Mangrove Watch (GMW) v4.1.12:** Data poligon mangrove global (DOI: `10.5281/zenodo.21346457`) digunakan sebagai pembanding eksternal lintas tahun (2017–2025) dengan evaluasi piksel langsung maupun toleransi spasial **30 meter**.

---

## ⚙️ Tahapan Pemrosesan & Cara Kerja Pipeline

```text
[Input: Paket Citra Sentinel-2 L2A (.zip)]
                    │
                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ TAHAP 1: Prapemrosesan, Penyelarasan Grid, & Masking Awan               │
│ • Reproyeksi seluruh band ke grid UTM Zona 51S (EPSG:32751, 10 m)       │
│ • Normalisasi nilai reflektan (0.0 – 1.0) & dekode kelas awan SCL       │
│ • Penapisan derau spasial: Filter Bilateral (d=5, σ_color=0.1, σ_space=3)│
│ • Konversi citra RGB ke ruang warna HSV (Hue, Saturation, Value)        │
└─────────────────────────────────────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ TAHAP 2: Segmentasi Kandidat Vegetasi Pesisir                           │
│ • Masker Badan Air: MNDWI = (B03 - B11) / (B03 + B11) > 0               │
│ • Zona Penyangga Pesisir: Distance Transform ≤ 300 meter dari garis air │
│ • Segmentasi Vegetasi: NDVI > 0,518 (ambang Otsu terkunci tahun 2020)   │
└─────────────────────────────────────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ TAHAP 3: Penyempurnaan Morfologi & Deteksi Tepi                         │
│ • Morphological Opening (disk radius 1) → menghapus bintik noise kecil  │
│ • Morphological Closing (disk radius 2) → menutup celah dalam kanopi    │
│ • Eliminasi objek kecil < 200 piksel (< 2,00 hektar)                    │
│ • Deteksi Tepi Canny (σ = 1) untuk mengekstrak batas luar kanopi        │
└─────────────────────────────────────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ TAHAP 4: Ekstraksi 15 Ciri & Klasifikasi SVM–GLCM                       │
│ • 6 Ciri Reflektan: B02, B03, B04, B08, B11, B12                        │
│ • 2 Indeks Spektral: NDVI dan NDWI                                      │
│ • 3 Kanal Warna: Hue, Saturation, Value (HSV)                           │
│ • 4 Tekstur GLCM kanal B08 (16 level, jendela 7×7, arah 0° & 90°):      │
│   Contrast, Homogeneity, Energy, Correlation                            │
│ • StandardScaler + Klasifikasi Support Vector Machine (Kernel RBF)      │
└─────────────────────────────────────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ TAHAP 5: Pasca-Pemrosesan & Keluaran Analisis                           │
│ • Pembersihan morfologi akhir (≥ 2 ha) & pelabelan patch terhubung      │
│ • Output: Luas mangrove (ha), koordinat pusat UTM tiap patch (CSV),     │
│   dan visualisasi peta ringkasan 4 panel resolusi tinggi (PNG 300 DPI)  │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Ringkasan Hasil Utama Penelitian

| Komponen Evaluasi | Hasil / Angka Utama | Interpretasi Ilmiah |
| :--- | :--- | :--- |
| **Restorasi Citra (Citra Acuan 2020)** | **PSNR = 35,59 dB** \| **SSIM = 0,954** | Filter Bilateral `(5, 0.1, 3)` mengungguli Gaussian (`32,27 dB`) dan Median (`30,61 dB`) |
| **Akurasi Model (Spatial Block CV)** | **Akurasi = 98,1%** \| **F1 = 0,981** \| **IoU = 0,963** | Penambahan tekstur GLCM meningkatkan akurasi dibanding spektral saja (`97,9%`) & *k*-NN (`97,7%`) |
| **Fitur Pembeda Terkuat (Skor Fisher)** | **B11 (`1,164`)** & **B12 (`1,105`)** | Kanal SWIR menangkap perbedaan kelembapan tajuk mangrove vs. vegetasi darat |
| **Kesesuaian vs. Global Mangrove Watch** | **Presisi = 85,4%–96,3%** (`96,9%–100%` tol. 30 m) | `IoU` peta penuh **0,530–0,614**; tingkat kepercayaan area terdeteksi sangat tinggi |
| **Dinamika Luas Tahunan (2017–2026)** | **110,78 ha – 186,94 ha** | Tahun 2017: `129,37 ha` (inti) / `129,12 ha` (bersama); Tahun 2026: `132,59 ha` (inti) |
| **Perubahan Bersih (2017 → 2026)** | **-4,11 ha (-3,2%)** | Berada jauh di bawah indikator derau empiris (`35,23 ha`) |
| **Uji Tren Regresi Linear 10 Tahun** | **Kemiringan tidak signifikan (`p > 0,13`)** | Tutupan mangrove inti Teluk Kendari relatif stabil tanpa tren degradasi drastis |

---

## 📁 Penjelasan Lengkap Setiap File & Folder

```text
mangrove-teluk-kendari/
├── app.py                                     # Aplikasi utama dashboard & live inference Streamlit
├── requirements.txt                           # Daftar pustaka Python untuk instalasi & deploy
├── README.md                                  # Dokumentasi lengkap penelitian dan panduan aplikasi
└── assets/                                    # Folder model terlatih, grafik, dan tabel hasil
    ├── model_mangrove_streamlit.joblib        # Bundel model SVM (RBF), StandardScaler, & parameter acuan
    ├── grid_referensi.json                    # Referensi sistem koordinat grid UTM 51S (EPSG:32751)
    ├── tabel_luas_per_tahun.csv               # Rekap luas mangrove & status bulan (inti/cadangan) 2017–2026
    ├── tabel_2017_2026.csv                    # Statistik luas tetap, loss, gain, & perubahan bersih 2017–2026
    ├── tabel_2020_2026.csv                    # Statistik perubahan bersih pasca-tahun acuan (2020–2026)
    ├── perubahan_berurutan_tren.csv           # Dinamika loss & gain antar-pasangan tahun inti berurutan
    ├── perubahan_kumulatif_tren.csv           # Akumulasi loss & gain tahunan terhadap baseline 2017
    ├── perubahan_2017_2026.png                # Peta spasial distribusi area tetap, loss, dan gain (2017–2026)
    ├── tabel_evaluasi_perbandingan_metode.csv # Tabel perbandingan performa SVM vs. k-NN (dengan/tanpa GLCM)
    ├── tabel_ciri_pembeda.csv                 # Peringkat 15 ciri spektral, HSV, & GLCM berdasarkan Skor Fisher
    ├── tabel_evaluasi_per_tahun.csv           # Stabilitas akurasi, presisi, recall, F1, dan IoU lintas tahun
    ├── tabel_luas_mangrove_semua_tahun.csv    # Evaluasi kesesuaian peta hasil terhadap Global Mangrove Watch
    ├── confusion_matrix.png                   # Matriks konfusi prediksi SVM + GLCM pada blok uji spasial
    ├── montase_mangrove_semua_tahun.png       # Visualisasi montase peta hasil klasifikasi tahun 2017–2026
    ├── tabel_psnr.csv                         # Hasil uji kuantitatif PSNR (dB) & SSIM untuk berbagai filter
    └── ringkasan_series.png                   # Grafik multi-panel tutupan awan, ambang Otsu, & luas kandidat
```

### Rincian Fungsi Tiap Komponen:
* **`app.py`**: Kode utama berbasis Python & Streamlit yang mengatur antarmuka 4 halaman, memuat aset CSV/PNG dari folder `assets/`, serta menjalankan fungsi `jalankan_inferensi_baru()` secara *real-time* ketika pengguna mengunggah file `.zip` Sentinel-2 baru.
* **`assets/model_mangrove_streamlit.joblib`**: Berkas serialisasi `joblib` yang menyimpan objek *pipeline* `StandardScaler + SVC(kernel='rbf')` terlatih, urutan indeks 15 ciri terpilih (`kol_akhir`), parameter pra-pemrosesan (`bilateral (5, 0.1, 3)`), dan ambang acuan `NDVI-Otsu = 0.518`.
* **`assets/grid_referensi.json`**: Menyimpan metadata resolusi (`10.0 m`) dan sistem proyeksi (`EPSG:32751`) sebagai standar penyelarasan spasial.
* **Kelompok Tabel & Peta Halaman 1 (`tabel_luas_per_tahun.csv`, `tabel_2017_2026.csv`, `tabel_2020_2026.csv`, `perubahan_berurutan_tren.csv`, `perubahan_kumulatif_tren.csv`, `perubahan_2017_2026.png`)**: Menyediakan data kuantitatif dan spasial dinamika ekosistem mangrove selama 10 tahun.
* **Kelompok Tabel & Gambar Halaman 2 (`tabel_evaluasi_perbandingan_metode.csv`, `tabel_ciri_pembeda.csv`, `tabel_evaluasi_per_tahun.csv`, `tabel_luas_mangrove_semua_tahun.csv`, `confusion_matrix.png`, `montase_mangrove_semua_tahun.png`)**: Menyajikan bukti validasi algoritma pembelajaran mesin dan seleksi ciri.
* **Kelompok Data Halaman 3 (`tabel_psnr.csv`, `ringkasan_series.png`)**: Mendokumentasikan pengujian kualitas restorasi filter spasial dan stabilitas segmentasi Otsu.

---

## 🚀 Panduan Instalasi & Demo Aplikasi (Lokal & Online)

### A. Menjalankan Aplikasi Secara Lokal (Laptop / PC)
1. **Unduh atau kloning repositori:**
   ```bash
   git clone https://github.com/<USERNAME_GITHUB>/mangrove-teluk-kendari.git
   cd mangrove-teluk-kendari
   ```
2. **Instal seluruh pustaka pendukung:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Jalankan server Streamlit:**
   ```bash
   streamlit run app.py
   ```
4. Buka browser pada alamat **`http://localhost:8501`**.

### B. Alur Demo Presentasi (4 Langkah Mudah)
1. **Halaman 1 (*Ringkasan & Tren Spasial-Temporal*):** Tunjukkan kartu metrik luas 2017–2026, jelaskan perbedaan titik hijau (bulan inti kemarau) dan titik oranye (bulan cadangan), serta simpulkan bahwa perubahan bersih `-4,11 ha` (`-3,2%`) berada dalam batas wajar derau alami sehingga tutupan mangrove inti tergolong stabil.
2. **Halaman 2 (*Evaluasi Model & Seleksi Ciri*):** Jelaskan keunggulan **SVM + GLCM (`98,1%` akurasi, `0,963` IoU)** dibanding *k*-NN, serta tunjukkan grafik Skor Fisher di mana pita **SWIR (`B11`, `B12`)** dan tekstur **GLCM** menjadi pemisah utama antara mangrove dan vegetasi darat.
3. **Halaman 3 (*Kualitas Citra & Segmentasi Otsu*):** Tunjukkan grafik **PSNR (`35,59 dB`)** yang membuktikan mengapa **Filter Bilateral `(5, 0.1, 3)`** dipilih dibanding *Gaussian* dan *Median*.
4. **Halaman 4 (*Prediksi Citra Sentinel-2 Baru — Live Demo*):**
   * Klik **"Browse files"** dan unggah file **`.zip` Sentinel-2** (yang berisi `B02, B03, B04, B08, B11, B12`, dan `SCL`).
   * Tunjukkan status kualitas awan otomatis (`SCL`), perbandingan luas kandidat (`NDVI-Otsu`) vs. luas akhir mangrove sejati (`SVM + GLCM`), dan jelaskan 3 tab visualisasi tahap demi tahap.
   * Perlihatkan tabel koordinat UTM tiap hamparan (*patch*) serta demo tombol unduh **Peta Ringkasan (PNG 300 DPI)** dan **Tabel Rincian Patch (CSV)**.

---

## 📜 Kredit Data & Referensi

* **Citra Satelit:** *Contains modified Copernicus Sentinel data [2017–2026]*, disediakan oleh European Space Agency (ESA) melalui Copernicus Data Space Ecosystem.
* **Data Pembanding Eksternal:** Bunting, P., et al. — *Global Mangrove Watch (GMW) v4.1.12* (`CC BY 4.0`, DOI: `10.5281/zenodo.21346457`).
* **Tim Peneliti:** Kelompok 13 — Mata Kuliah Pengolahan Citra Digital, Program Studi Ilmu Komputer, Universitas Halu Oleo (2026).
