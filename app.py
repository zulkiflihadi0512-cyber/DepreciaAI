import io
import pandas as pd
import plotly.express as px
import streamlit as st

from ai_models import (
    detect_asset_anomalies,
    evaluasi_kondisi_aset,
    evaluate_portfolio_summary,
    generate_asset_recommendation,
    predict_portfolio_trend,
)
from data_processing import (
    build_portfolio_projection,
    clean_data,
    enrich_depreciation_dataframe,
)

# Konfigurasi Halaman (Tanpa Sidebar, selaras dengan pola AccuBiz AI)
st.set_page_config(page_title="DepreciaAI", layout="wide")

st.title("🏭 DepreciaAI")
st.subheader("Sistem Informasi Akuntansi Berbasis AI untuk Perhitungan & Evaluasi Penyusutan Aset Tetap")
st.markdown("Otomatisasi Penyusutan Aset (Garis Lurus, Saldo Menurun Ganda, Jumlah Angka Tahun), Deteksi Anomali AI & Pendukung Keputusan CapEx")

# --- FITUR UJI COBA (Ditanam langsung di kode agar tidak error FileNotFoundError) ---
st.markdown("---")
st.write("**Mode Uji Coba: Unduh atau muat langsung data sampel aset tetap perusahaan di bawah ini.**")

csv_data = """Nama_Aset,Kategori,Harga_Perolehan,Nilai_Residu,Umur_Ekonomis,Tahun_Pakai,Metode,Biaya_Pemeliharaan_Tahunan
Mesin Produksi CNC,Mesin,500000000,50000000,10,4,Garis Lurus,18000000
Kendaraan Operasional Box,Kendaraan,320000000,40000000,8,6,Saldo Menurun Ganda,28000000
Server Data Center,IT & Elektronik,180000000,10000000,5,4,Saldo Menurun Ganda,22000000
Gedung Gudang Utama,Bangunan,1500000000,300000000,20,5,Garis Lurus,25000000
Forklift Gudang,Alat Berat,240000000,20000000,8,7,Jumlah Angka Tahun,35000000
Laptop Tim Keuangan,IT & Elektronik,90000000,5000000,4,1,Garis Lurus,2500000
Generator Listrik 100kVA,Mesin,210000000,15000000,10,9,Garis Lurus,42000000
AC Sentral Kantor,Peralatan,120000000,10000000,8,3,Jumlah Angka Tahun,6000000"""

col_dl, col_demo = st.columns([1, 1])
with col_dl:
    st.download_button(
        label="📥 Unduh Data Uji Coba (CSV)",
        data=csv_data.encode("utf-8"),
        file_name="data_uji_coba_deprecia_ai.csv",
        mime="text/csv",
    )
with col_demo:
    use_sample = st.checkbox("🚀 Gunakan Data Uji Coba Langsung (Tanpa Upload)", value=False)

st.markdown("---")

# --- UPLOAD DATA & KONFIGURASI METODE ---
st.write("**Mulai Analisis: Unggah daftar aset tetap perusahaan Anda (CSV/Excel).**")
uploaded_file = st.file_uploader("Unggah File Data Aset (CSV/Excel)", type=["csv", "xlsx"])

method_choice = st.selectbox(
    "Pilih Metode Perhitungan Penyusutan:",
    [
        "Sesuai Kolom 'Metode' di File",
        "Simulasi Semua: Garis Lurus",
        "Simulasi Semua: Saldo Menurun Ganda",
        "Simulasi Semua: Jumlah Angka Tahun",
    ],
)

method_override = None
if method_choice.startswith("Simulasi Semua: "):
    method_override = method_choice.replace("Simulasi Semua: ", "")

df_raw = None
if uploaded_file is not None:
    if uploaded_file.name.endswith(".csv"):
        df_raw = pd.read_csv(uploaded_file)
    else:
        df_raw = pd.read_excel(uploaded_file)
elif use_sample:
    df_raw = pd.read_csv(io.StringIO(csv_data))

if df_raw is not None:
    try:
        df_clean = clean_data(df_raw)
        df_eval = enrich_depreciation_dataframe(df_clean, method_override=method_override)

        # Evaluasi status kondisi & deteksi anomali AI
        statuses = df_eval.apply(evaluasi_kondisi_aset, axis=1)
        df_eval["Status_Kondisi"] = [f"{icon} {status}" for status, icon in statuses]
        df_eval["Status_Anomali_AI"] = detect_asset_anomalies(df_eval)
        df_eval["Rekomendasi_AI"] = df_eval.apply(generate_asset_recommendation, axis=1)

        with st.expander("Lihat Detail Tabel Perhitungan Penyusutan & Evaluasi Aset"):
            st.dataframe(df_eval, use_container_width=True)

        # --- 1. RINGKASAN PORTOFOLIO & EVALUASI KESEHATAN ASET ---
        st.header("1. Ringkasan Penyusutan & Evaluasi Kesehatan Aset Tetap")

        total_cost = df_eval["Harga_Perolehan"].sum()
        total_annual_dep = df_eval["Penyusutan_Tahunan"].sum()
        total_accum_dep = df_eval["Akumulasi_Penyusutan"].sum()
        total_book_val = df_eval["Nilai_Buku"].sum()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Harga Perolehan", f"Rp {total_cost:,.0f}")
        m2.metric("Beban Penyusutan Tahun Ini", f"Rp {total_annual_dep:,.0f}")
        m3.metric("Total Akumulasi Penyusutan", f"Rp {total_accum_dep:,.0f}")
        m4.metric("Total Nilai Buku Saat Ini", f"Rp {total_book_val:,.0f}")

        portfolio_msg, portfolio_icon = evaluate_portfolio_summary(df_eval)
        if portfolio_icon == "✅":
            st.success(f"{portfolio_icon} **Evaluasi Portofolio:** {portfolio_msg}")
        elif portfolio_icon == "⚠️":
            st.warning(f"{portfolio_icon} **Evaluasi Portofolio:** {portfolio_msg}")
        else:
            st.error(f"{portfolio_icon} **Evaluasi Portofolio:** {portfolio_msg}")

        c1, c2 = st.columns(2)
        with c1:
            fig_book = px.bar(
                df_eval,
                x="Nama_Aset",
                y=["Nilai_Buku", "Akumulasi_Penyusutan"],
                title="Perbandingan Nilai Buku vs Akumulasi Penyusutan per Aset",
                barmode="stack",
            )
            st.plotly_chart(fig_book, use_container_width=True)

        with c2:
            fig_ratio = px.scatter(
                df_eval,
                x="Rasio_Penyusutan_Persen",
                y="Rasio_Pemeliharaan_Persen",
                size="Harga_Perolehan",
                color="Status_Anomali_AI",
                hover_name="Nama_Aset",
                title="Peta Evaluasi AI: Rasio Penyusutan vs Rasio Pemeliharaan (%)",
            )
            fig_ratio.add_vline(x=80, line_dash="dash", line_color="red", annotation_text="Batas Penyusutan Tinggi (80%)")
            fig_ratio.add_hline(y=30, line_dash="dash", line_color="orange", annotation_text="Batas Pemeliharaan Tinggi (30%)")
            st.plotly_chart(fig_ratio, use_container_width=True)

        # --- 2. AI PREDIKSI TREN & REKOMENDASI KEPUTUSAN ---
        st.header("2. AI Prediksi Beban Penyusutan & Rekomendasi Keputusan")

        proj_df = build_portfolio_projection(df_clean, horizon_years=5, method_override=method_override)
        pred_next_dep = predict_portfolio_trend(proj_df, "Total_Penyusutan_Tahunan")
        pred_next_book = predict_portfolio_trend(proj_df, "Total_Nilai_Buku")

        p1, p2 = st.columns(2)
        with p1:
            if pred_next_dep is not None:
                st.metric("🔮 Prediksi AI Beban Penyusutan (Tahun +6)", f"Rp {pred_next_dep:,.0f}")
            fig_proj_dep = px.line(
                proj_df,
                x="Tahun_Ke",
                y="Total_Penyusutan_Tahunan",
                markers=True,
                title="Proyeksi Beban Penyusutan Tahunan Portofolio (5 Tahun)",
            )
            st.plotly_chart(fig_proj_dep, use_container_width=True)

        with p2:
            if pred_next_book is not None:
                st.metric("🔮 Prediksi AI Total Nilai Buku (Tahun +6)", f"Rp {pred_next_book:,.0f}")
            fig_proj_book = px.line(
                proj_df,
                x="Tahun_Ke",
                y="Total_Nilai_Buku",
                markers=True,
                title="Proyeksi Penurunan Nilai Buku Portofolio (5 Tahun)",
            )
            st.plotly_chart(fig_proj_book, use_container_width=True)

        st.subheader("📋 Daftar Rekomendasi Keputusan per Aset (DSS)")
        summary_cols = [
            "Nama_Aset",
            "Kategori",
            "Metode_Terhitung",
            "Penyusutan_Tahunan",
            "Nilai_Buku",
            "Sisa_Umur_Ekonomis",
            "Status_Kondisi",
            "Status_Anomali_AI",
            "Rekomendasi_AI",
        ]
        st.dataframe(df_eval[summary_cols], use_container_width=True)

    except Exception as e:
        st.error(f"Terjadi kesalahan saat memproses data aset: {e}. Pastikan format kolom sesuai dengan data uji coba.")
