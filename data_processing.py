import pandas as pd

NUMERIC_COLS = [
    "Harga_Perolehan",
    "Nilai_Residu",
    "Umur_Ekonomis",
    "Tahun_Pakai",
    "Biaya_Pemeliharaan_Tahunan",
]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Membersihkan data aset tetap dan memastikan kolom numerik valid."""
    df = df.dropna(how="all").copy()

    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    if "Biaya_Pemeliharaan_Tahunan" not in df.columns:
        df["Biaya_Pemeliharaan_Tahunan"] = 0.0

    if "Metode" not in df.columns:
        df["Metode"] = "Garis Lurus"
    else:
        df["Metode"] = df["Metode"].fillna("Garis Lurus").astype(str).str.strip()

    if "Nama_Aset" not in df.columns:
        df["Nama_Aset"] = [f"Aset-{i + 1}" for i in range(len(df))]

    if "Kategori" not in df.columns:
        df["Kategori"] = "Umum"

    return df


def _calc_straight_line(cost: float, salvage: float, life: int, years_used: int):
    if life <= 0 or cost <= salvage:
        return 0.0, 0.0, max(cost, salvage)
    annual = (cost - salvage) / life
    effective_years = max(0, min(years_used, life))
    accumulated = annual * effective_years
    book_value = max(salvage, cost - accumulated)
    current_annual = annual if 0 < years_used <= life else (annual if years_used == 0 else 0.0)
    return current_annual, accumulated, book_value


def _calc_double_declining(cost: float, salvage: float, life: int, years_used: int):
    if life <= 0 or cost <= salvage:
        return 0.0, 0.0, max(cost, salvage)
    rate = 2.0 / life
    book_val = cost
    accumulated = 0.0
    last_dep = 0.0
    effective_years = max(0, min(years_used, life))

    if effective_years == 0:
        first_dep = min(book_val * rate, max(0.0, book_val - salvage))
        return first_dep, 0.0, cost

    for _ in range(effective_years):
        dep = book_val * rate
        if book_val - dep < salvage:
            dep = max(0.0, book_val - salvage)
        book_val -= dep
        accumulated += dep
        last_dep = dep

    return last_dep, accumulated, max(salvage, book_val)


def _calc_sum_of_years(cost: float, salvage: float, life: int, years_used: int):
    if life <= 0 or cost <= salvage:
        return 0.0, 0.0, max(cost, salvage)
    syd = life * (life + 1) / 2.0
    depreciable_base = cost - salvage
    effective_years = max(0, min(years_used, life))

    if effective_years == 0:
        first_dep = depreciable_base * (life / syd)
        return first_dep, 0.0, cost

    accumulated = 0.0
    last_dep = 0.0
    for t in range(1, effective_years + 1):
        dep = depreciable_base * ((life - t + 1) / syd)
        accumulated += dep
        last_dep = dep

    book_val = max(salvage, cost - accumulated)
    return last_dep, accumulated, book_val


def calculate_asset_depreciation(row: pd.Series, method_override: str | None = None) -> dict:
    """Menghitung penyusutan tahunan, akumulasi penyusutan, dan nilai buku satu aset."""
    cost = max(0.0, float(row.get("Harga_Perolehan", 0.0)))
    salvage = max(0.0, float(row.get("Nilai_Residu", 0.0)))
    if salvage > cost:
        salvage = cost
    life = max(0, int(round(float(row.get("Umur_Ekonomis", 0)))))
    years_used = max(0, int(round(float(row.get("Tahun_Pakai", 0)))))
    method = (method_override or str(row.get("Metode", "Garis Lurus"))).strip().lower()

    if "menurun" in method or "declining" in method or "ddb" in method:
        annual, accumulated, book_val = _calc_double_declining(cost, salvage, life, years_used)
        method_label = "Saldo Menurun Ganda"
    elif "angka tahun" in method or "syd" in method or "sum" in method:
        annual, accumulated, book_val = _calc_sum_of_years(cost, salvage, life, years_used)
        method_label = "Jumlah Angka Tahun"
    else:
        annual, accumulated, book_val = _calc_straight_line(cost, salvage, life, years_used)
        method_label = "Garis Lurus"

    depreciable_base = max(0.0, cost - salvage)
    dep_ratio = (accumulated / depreciable_base * 100.0) if depreciable_base > 0 else 0.0
    remaining_life = max(0, life - years_used)
    maint = max(0.0, float(row.get("Biaya_Pemeliharaan_Tahunan", 0.0)))
    maint_to_book_ratio = (maint / book_val * 100.0) if book_val > 0 else (100.0 if maint > 0 else 0.0)

    return {
        "Metode_Terhitung": method_label,
        "Penyusutan_Tahunan": annual,
        "Akumulasi_Penyusutan": accumulated,
        "Nilai_Buku": book_val,
        "Rasio_Penyusutan_Persen": min(100.0, dep_ratio),
        "Sisa_Umur_Ekonomis": remaining_life,
        "Rasio_Pemeliharaan_Persen": maint_to_book_ratio,
    }


def enrich_depreciation_dataframe(df: pd.DataFrame, method_override: str | None = None) -> pd.DataFrame:
    """Menambahkan seluruh metrik perhitungan penyusutan ke DataFrame aset."""
    if df.empty:
        return df.copy()

    calc_rows = [calculate_asset_depreciation(row, method_override=method_override) for _, row in df.iterrows()]
    calc_df = pd.DataFrame(calc_rows, index=df.index)
    result = pd.concat([df.copy(), calc_df], axis=1)
    return result


def build_portfolio_projection(df: pd.DataFrame, horizon_years: int = 5, method_override: str | None = None) -> pd.DataFrame:
    """Menyusun proyeksi total penyusutan tahunan dan nilai buku portofolio untuk beberapa tahun ke depan."""
    if df.empty:
        return pd.DataFrame(columns=["Tahun_Ke", "Total_Penyusutan_Tahunan", "Total_Nilai_Buku"])

    records = []
    for offset in range(horizon_years + 1):
        shifted = df.copy()
        shifted["Tahun_Pakai"] = shifted["Tahun_Pakai"] + offset
        enriched = enrich_depreciation_dataframe(shifted, method_override=method_override)
        records.append(
            {
                "Tahun_Ke": f"Tahun +{offset}",
                "Offset": offset,
                "Total_Penyusutan_Tahunan": enriched["Penyusutan_Tahunan"].sum(),
                "Total_Nilai_Buku": enriched["Nilai_Buku"].sum(),
            }
        )
    return pd.DataFrame(records)
