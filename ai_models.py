import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression


def predict_portfolio_trend(projection_df: pd.DataFrame, target_col: str):
    """Memprediksi tren nilai portofolio aset 1 periode setelah horizon menggunakan Linear Regression."""
    if projection_df is None or len(projection_df) < 3 or target_col not in projection_df.columns:
        return None

    X = np.arange(len(projection_df)).reshape(-1, 1)
    y = projection_df[target_col].values

    model = LinearRegression()
    model.fit(X, y)

    next_period = np.array([[len(projection_df)]])
    prediction = float(model.predict(next_period)[0])
    return max(0.0, prediction)


def detect_asset_anomalies(df: pd.DataFrame) -> pd.Series:
    """Mendeteksi aset dengan pola penyusutan atau biaya pemeliharaan anomali menggunakan Isolation Forest."""
    if df.empty:
        return pd.Series(dtype=str)

    if len(df) < 4:
        return pd.Series(["Normal"] * len(df), index=df.index)

    feature_cols = [
        "Rasio_Penyusutan_Persen",
        "Rasio_Pemeliharaan_Persen",
        "Sisa_Umur_Ekonomis",
    ]
    available = [c for c in feature_cols if c in df.columns]
    if not available:
        return pd.Series(["Normal"] * len(df), index=df.index)

    X = df[available].fillna(0.0).values
    model = IsolationForest(contamination=0.2, random_state=42)
    preds = model.fit_predict(X)
    return pd.Series(["Anomali" if p == -1 else "Normal" for p in preds], index=df.index)


def evaluasi_kondisi_aset(row: pd.Series) -> tuple[str, str]:
    """Menentukan status kesehatan & kelayakan aset tetap."""
    dep_ratio = float(row.get("Rasio_Penyusutan_Persen", 0.0))
    rem_life = float(row.get("Sisa_Umur_Ekonomis", 0.0))
    maint_ratio = float(row.get("Rasio_Pemeliharaan_Persen", 0.0))

    if rem_life <= 0 or dep_ratio >= 90.0 or maint_ratio >= 40.0:
        return "Kritis / Layak Peremajaan", "❌"
    elif dep_ratio >= 65.0 or rem_life <= 2 or maint_ratio >= 20.0:
        return "Perlu Evaluasi / Pemantauan", "⚠️"
    else:
        return "Optimal / Produktif", "✅"


def generate_asset_recommendation(row: pd.Series) -> str:
    """Memberikan rekomendasi keputusan berbasis aturan + hasil deteksi AI untuk tiap aset."""
    rem_life = float(row.get("Sisa_Umur_Ekonomis", 0.0))
    dep_ratio = float(row.get("Rasio_Penyusutan_Persen", 0.0))
    maint_ratio = float(row.get("Rasio_Pemeliharaan_Persen", 0.0))
    anomaly = row.get("Status_Anomali_AI", "Normal")

    reasons = []
    if rem_life <= 0:
        reasons.append("umur ekonomis telah habis (pertimbangkan penggantian/penghapusan aset)")
    elif dep_ratio >= 85.0:
        reasons.append("akumulasi penyusutan >85% (siapkan anggaran capex peremajaan)")

    if maint_ratio >= 35.0:
        reasons.append("biaya pemeliharaan tinggi terhadap nilai buku (tidak efisien dipertahankan)")
    elif maint_ratio >= 20.0:
        reasons.append("biaya pemeliharaan mulai meningkat (evaluasi efektivitas operasional)")

    if anomaly == "Anomali":
        reasons.append("terdeteksi anomali oleh AI dibanding portofolio aset lain")

    if not reasons:
        return "Pertahankan penggunaan aset dan lanjutkan jadwal pemeliharaan rutin."
    return "Rekomendasi: " + "; ".join(reasons).capitalize() + "."


def evaluate_portfolio_summary(df: pd.DataFrame) -> tuple[str, str]:
    """Menilai kesehatan portofolio aset tetap perusahaan secara keseluruhan."""
    if df.empty:
        return "Data kosong", "⚠️"

    total_cost = df["Harga_Perolehan"].sum()
    total_book = df["Nilai_Buku"].sum()
    avg_dep_ratio = (1.0 - (total_book / total_cost)) * 100.0 if total_cost > 0 else 0.0
    critical_count = (df["Status_Kondisi"].str.contains("Kritis", na=False)).sum()
    critical_share = critical_count / len(df) * 100.0

    if avg_dep_ratio >= 75.0 or critical_share >= 40.0:
        return (
            "Portofolio Aset Menua — Mayoritas aset mendekati akhir masa manfaat. "
            "Segera susun rencana peremajaan (CapEx) dan evaluasi efisiensi biaya pemeliharaan.",
            "❌",
        )
    elif avg_dep_ratio >= 50.0 or critical_share >= 20.0:
        return (
            "Portofolio Cukup Terkendali — Sebagian aset memasuki fase penyusutan lanjut. "
            "Jadwalkan audit fisik dan bandingkan metode penyusutan untuk optimasi pajak.",
            "⚠️",
        )
    else:
        return (
            "Portofolio Aset Sehat & Produktif — Sisa umur ekonomis mayoritas aset masih panjang "
            "dengan rasio nilai buku yang baik.",
            "✅",
        )
