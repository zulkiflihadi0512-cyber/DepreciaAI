# 🏭 DepreciaAI

**Sistem Informasi Akuntansi Berbasis Artificial Intelligence untuk Perhitungan dan Evaluasi Penyusutan Aset Tetap Perusahaan**

DepreciaAI adalah aplikasi *web* interaktif berbasis Streamlit yang dirancang untuk membantu perusahaan menghitung beban penyusutan aset tetap secara akurat, mengevaluasi kelayakan dan efisiensi aset menggunakan *Machine Learning*, serta memberikan rekomendasi keputusan investasi/peremajaan (*CapEx*) secara otomatis.

## ✨ Fitur Utama

1. **Upload Data Mudah & Mode Uji Coba:** Mendukung file CSV dan Excel daftar aset tetap perusahaan, dilengkapi dataset sampel bawaan yang bisa langsung dijalankan atau diunduh.
2. **Perhitungan Penyusutan Multi-Metode:**
   * **Garis Lurus (*Straight-Line*):** Penyusutan merata sepanjang umur ekonomis.
   * **Saldo Menurun Ganda (*Double Declining Balance*):** Penyusutan dipercepat di tahun-tahun awal.
   * **Jumlah Angka Tahun (*Sum-of-the-Years'-Digits*):** Penyusutan berbasis bobot sisa umur ekonomis.
   * Mendukung simulasi perbandingan metode secara instan untuk seluruh portofolio aset.
3. **Evaluasi AI & Deteksi Anomali:**
   * **Isolation Forest:** Mendeteksi aset dengan pola rasio penyusutan atau biaya pemeliharaan yang tidak wajar dibanding portofolio lainnya.
   * **Prediksi Tren (Linear Regression):** Memproyeksikan beban penyusutan dan total nilai buku portofolio hingga beberapa periode ke depan.
4. **Sistem Pendukung Keputusan (DSS):** Memberikan status kesehatan tiap aset (*Optimal*, *Perlu Evaluasi*, *Kritis / Layak Peremajaan*) serta rekomendasi tindakan otomatis.

## 🛠️ Teknologi yang Digunakan

* **Bahasa Pemrograman:** Python 3.x
* **Framework Web:** Streamlit
* **Data Science & AI:** Pandas, NumPy, Scikit-Learn (`LinearRegression`, `IsolationForest`)
* **Visualisasi Data:** Plotly Express

## 📂 Struktur Repositori

```text
DepreciaAI/
├── app.py                        # File utama aplikasi Streamlit (UI & Visualisasi)
├── data_processing.py            # Modul pembersihan data & mesin perhitungan penyusutan
├── ai_models.py                  # Algoritma prediksi Linear Regression, Isolation Forest & DSS
├── requirements.txt              # Daftar dependensi library Python
├── data_uji_coba_deprecia_ai.csv # Dataset sampel aset tetap untuk pengujian
└── README.md                     # Dokumentasi proyek
```

## 🚀 Cara Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```
