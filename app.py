import io
import json
import zipfile
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject, transform_bounds
from scipy import ndimage as ndi
from skimage import color, feature, morphology
import streamlit as st

st.set_page_config(
    page_title="Dashboard Pemantauan Mangrove Teluk Kendari",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# TEMA & STYLING CSS (KONTRAS TINGGI, RAPI, AMAN DI DARK & LIGHT MODE)
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Latar & kontainer utama lebih lega */
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
    }

    /* Kartu metrik dengan kontras tinggi dan border jelas */
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.88), rgba(30, 41, 59, 0.85));
        border: 1px solid rgba(45, 212, 191, 0.35);
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.18);
    }
    [data-testid="stMetricLabel"] p {
        color: #cbd5e1 !important;
        font-size: 0.9rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.01em;
    }
    [data-testid="stMetricValue"] {
        color: #f8fafc !important;
        font-size: 1.8rem !important;
        font-weight: 700 !important;
    }

    /* Kotak alert (info, success, warning, error) tetap terang & tajam */
    [data-testid="stAlert"] {
        border-radius: 12px;
        border-left-width: 5px;
    }
    [data-testid="stAlert"] p, [data-testid="stAlert"] li {
        color: inherit !important;
        line-height: 1.55;
    }

    /* Styling Tab agar rapi & mudah dibaca */
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        padding: 10px 18px !important;
        border-radius: 8px 8px 0 0 !important;
    }

    /* Expander & Tabel lebih rapi */
    [data-testid="stExpander"] {
        border: 1px solid rgba(148, 163, 184, 0.3);
        border-radius: 12px;
    }

    /* Tombol download lebih menonjol */
    [data-testid="stDownloadButton"] button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.6rem 1rem !important;
        border: 1px solid rgba(45, 212, 191, 0.45) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# KONFIGURASI DIREKTORI REPO GITHUB
# ------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
ASSETS_DIR = BASE_DIR / "assets"
MODEL_PATH = ASSETS_DIR / "model_mangrove_streamlit.joblib"
GRID_REF_PATH = ASSETS_DIR / "grid_referensi.json"

BANDS_6 = ["B02", "B03", "B04", "B08", "B11", "B12"]
BANDS_WAJIB = ["B02", "B03", "B04", "B08", "B11"]
CLOUD_CLASSES = [3, 8, 9, 10]
NODATA_CLASS = 0
SCALE = 65535.0
OFFSET = 0.0

PALET_SCL = {
    0: (0, 0, 0), 1: (255, 0, 0), 2: (47, 47, 47), 3: (100, 50, 0),
    4: (0, 160, 0), 5: (255, 230, 90), 6: (0, 0, 255), 7: (128, 128, 128),
    8: (192, 192, 192), 9: (255, 255, 255), 10: (100, 200, 255), 11: (255, 150, 255),
}


@st.cache_resource
def load_assets():
    model_bundle = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    grid_ref = json.loads(GRID_REF_PATH.read_text()) if GRID_REF_PATH.exists() else None
    return model_bundle, grid_ref


@st.cache_data
def load_csv(rel_path: str):
    p = ASSETS_DIR / rel_path
    return pd.read_csv(p) if p.exists() else None


# ------------------------------------------------------------------
# UTILITAS PIPELINE PREDIKSI (100% IDENTIK DENGAN NOTEBOOK COLAB)
# ------------------------------------------------------------------
def decode_scl_array(arr: np.ndarray) -> np.ndarray:
    if arr.shape[0] == 1:
        if arr.max() > 11:
            raise ValueError("SCL 1-band bukan kode kelas valid (0-11).")
        return arr[0].astype(np.uint8)
    rgb = arr[:3].astype(np.float32)
    if rgb.max() > 255:
        rgb = rgb / 257.0
    rgb = np.moveaxis(rgb, 0, -1)
    best = np.full(rgb.shape[:2], 1e9, dtype=np.float32)
    kode = np.zeros(rgb.shape[:2], dtype=np.uint8)
    for k, w in PALET_SCL.items():
        dist = ((rgb - np.array(w, dtype=np.float32)) ** 2).sum(-1)
        lbh = dist < best
        best[lbh] = dist[lbh]
        kode[lbh] = k
    return kode


def selaras_band(arr: np.ndarray, src_tf, src_crs, grid: dict, resampling):
    dst_tf = Affine(grid["res"], 0, grid["left"], 0, -grid["res"], grid["top"])
    dst = np.zeros((grid["height"], grid["width"]), dtype=arr.dtype)
    reproject(
        arr, dst,
        src_transform=src_tf, src_crs=src_crs,
        dst_transform=dst_tf, dst_crs=grid["crs"],
        resampling=resampling, src_nodata=0, dst_nodata=0,
    )
    ada = np.zeros((grid["height"], grid["width"]), dtype=np.uint8)
    reproject(
        np.ones(arr.shape, dtype=np.uint8), ada,
        src_transform=src_tf, src_crs=src_crs,
        dst_transform=dst_tf, dst_crs=grid["crs"],
        resampling=Resampling.nearest, src_nodata=0, dst_nodata=0,
    )
    return dst, ada.astype(bool)


def baca_band_dari_zip(zip_bytes: bytes, grid_ref: dict | None):
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = [
            n for n in zf.namelist()
            if n.lower().endswith((".tif", ".tiff"))
            and not Path(n).name.startswith("._")
            and "true_color" not in n.lower()
        ]
        if not names:
            raise ValueError("File ZIP tidak berisi citra GeoTIFF (.tif/.tiff).")

        tifs_by_band = {}
        for n in names:
            up = Path(n).stem.upper()
            if "SCL" in up or "CLASSIFICATION" in up:
                tifs_by_band["SCL"] = n
                continue
            for b in BANDS_6:
                if up.endswith(f"_{b}") or up == b or f"_{b}_" in up:
                    tifs_by_band[b] = n

        if not all(b in tifs_by_band for b in BANDS_WAJIB):
            missing = [b for b in BANDS_WAJIB if b not in tifs_by_band]
            raise ValueError(f"Band wajib tidak lengkap di dalam ZIP: {missing}")

        with rasterio.MemoryFile(zf.read(tifs_by_band["B04"])) as mem:
            with mem.open() as src:
                l, b, r, t = transform_bounds(src.crs, "EPSG:32751", *src.bounds)
        l, b = np.ceil(l / 10.0) * 10.0, np.ceil(b / 10.0) * 10.0
        r, t = np.floor(r / 10.0) * 10.0, np.floor(t / 10.0) * 10.0
        grid = dict(
            crs="EPSG:32751",
            left=float(l),
            top=float(t),
            res=10.0,
            width=int((r - l) / 10.0),
            height=int((t - b) / 10.0),
        )

        bands = {}
        nodata = None
        cakupan = None
        for b_name in BANDS_6:
            if b_name not in tifs_by_band:
                continue
            with rasterio.MemoryFile(zf.read(tifs_by_band[b_name])) as mem:
                with mem.open() as src:
                    dn = src.read(1).astype(np.float32)
                    tf, cr = src.transform, src.crs
            dn, ada = selaras_band(dn, tf, cr, grid, Resampling.bilinear)
            nodata = (dn == 0) if nodata is None else (nodata | (dn == 0))
            cakupan = ada if cakupan is None else (cakupan & ada)
            skala_aktif = SCALE if np.nanmax(dn) > 10000.0 else (10000.0 if np.nanmax(dn) > 2.0 else 1.0)
            bands[b_name] = np.clip((dn - OFFSET) / skala_aktif, 0.0, 1.0).astype(np.float32)

        if "SCL" in tifs_by_band:
            with rasterio.MemoryFile(zf.read(tifs_by_band["SCL"])) as mem:
                with mem.open() as src:
                    scl_raw = src.read()
                    tf_s, cr_s = src.transform, src.crs
            kode = decode_scl_array(scl_raw)
            scl, _ = selaras_band(kode, tf_s, cr_s, grid, Resampling.nearest)
            nodata = nodata | ~cakupan | (scl == NODATA_CLASS)
            awan = np.isin(scl, CLOUD_CLASSES) & ~nodata
            awan_pct = float(awan.sum() / max((~nodata).sum(), 1) * 100.0)
            valid = ~nodata & ~awan
        else:
            nodata = nodata | ~cakupan
            awan_pct = 0.0
            valid = ~nodata

        return bands, valid, awan_pct, grid


def terapkan_filter(x: np.ndarray, jenis: str, par):
    x = x.astype(np.float32)
    if jenis == "gaussian":
        return cv2.GaussianBlur(x, (par, par), 0)
    if jenis == "median":
        return ndi.median_filter(x, size=par)
    d_, sc, ss = par
    rng = float(np.percentile(x, 99) - np.percentile(x, 1))
    return cv2.bilateralFilter(x, d_, float(sc * rng), ss)


def hitung_glcm_nir(nir: np.ndarray, level: int = 16, win: int = 7, nir_max: float = 0.5, arah=((0, 1), (1, 0))):
    q = np.floor(np.clip(nir / nir_max, 0.0, 0.999999) * level).astype(np.int16)
    H, W = q.shape
    hasil = {k: np.zeros((H, W), np.float32) for k in ("contrast", "homogeneity", "energy", "correlation")}
    ker = (win, win)
    for dy, dx in arah:
        a, b = q[: H - dy, : W - dx], q[dy:, dx:]
        ea = [a == i for i in range(level)]
        eb = [b == i for i in range(level)]
        valid = np.zeros((H, W), np.float32)
        valid[: H - dy, : W - dx] = 1
        N = np.maximum(cv2.boxFilter(valid, -1, ker, normalize=False, borderType=cv2.BORDER_CONSTANT), 1)
        con = np.zeros((H, W), np.float32)
        hom = con.copy()
        asm = con.copy()
        mu = con.copy()
        m2 = con.copy()
        cross = con.copy()
        buf = np.zeros((H, W), np.float32)
        for i in range(level):
            for j in range(i, level):
                ind = (ea[i] & eb[j]).astype(np.float32)
                if i != j:
                    ind += ea[j] & eb[i]
                buf[: H - dy, : W - dx] = ind
                S = cv2.boxFilter(buf, -1, ker, normalize=False, borderType=cv2.BORDER_CONSTANT)
                if i == j:
                    P_ = S / N
                    hom += P_
                    asm += P_ * P_
                    mu += i * P_
                    m2 += i * i * P_
                    cross += i * i * P_
                else:
                    P_ = S / (2 * N)
                    d2 = (i - j) ** 2
                    con += 2 * d2 * P_
                    hom += 2 * P_ / (1 + d2)
                    asm += 2 * P_ * P_
                    mu += (i + j) * P_
                    m2 += (i * i + j * j) * P_
                    cross += 2 * i * j * P_
        var = m2 - mu * mu
        corr = np.where(var > 1e-6, (cross - mu * mu) / np.maximum(var, 1e-6), 1.0)
        for k, v in (("contrast", con), ("homogeneity", hom), ("energy", np.sqrt(asm)), ("correlation", corr)):
            hasil[k] += v / len(arah)
    return hasil


def penyempurnaan_morfologi(mask: np.ndarray, valid: np.ndarray, min_patch: int = 200):
    m = mask & valid
    m = morphology.opening(m, morphology.disk(1))
    m = morphology.closing(m, morphology.disk(2))
    m = morphology.remove_small_objects(m, min_size=min_patch)
    tepi = feature.canny(m.astype(float), sigma=1)
    _, n_patch = ndi.label(m)
    return m, tepi, int(n_patch)


def rangkum_patch_tabel(mask_akhir: np.ndarray, ndvi: np.ndarray, grid: dict) -> pd.DataFrame:
    lbl, n_p = ndi.label(mask_akhir)
    if n_p == 0:
        return pd.DataFrame(columns=["Patch_ID", "Jumlah_Piksel", "Luas_ha", "Proporsi_%", "Rerata_NDVI", "Easting_X_m", "Northing_Y_m"])
    px_ha = (grid["res"] ** 2) / 1e4
    total_px = max(int(mask_akhir.sum()), 1)
    rows = []
    for pid in range(1, n_p + 1):
        m_p = lbl == pid
        n_px = int(m_p.sum())
        ys, xs = np.where(m_p)
        cx, cy = float(xs.mean()), float(ys.mean())
        east = grid["left"] + (cx + 0.5) * grid["res"]
        north = grid["top"] - (cy + 0.5) * grid["res"]
        rows.append({
            "Patch_ID": f"Patch #{pid}",
            "Jumlah_Piksel": n_px,
            "Luas_ha": round(n_px * px_ha, 2),
            "Proporsi_%": round(100.0 * n_px / total_px, 1),
            "Rerata_NDVI": round(float(ndvi[m_p].mean()), 3),
            "Easting_X_m": round(east, 1),
            "Northing_Y_m": round(north, 1),
        })
    df_p = pd.DataFrame(rows).sort_values("Luas_ha", ascending=False).reset_index(drop=True)
    df_p["Patch_ID"] = [f"Patch #{i+1}" for i in range(len(df_p))]
    return df_p


def jalankan_inferensi_baru(zip_bytes: bytes, bundle: dict, grid_ref: dict | None):
    bands, valid, awan_pct, grid = baca_band_dari_zip(zip_bytes, grid_ref)
    nama_ciri = bundle["nama_ciri"]
    if "B12" in nama_ciri and "B12" not in bands:
        raise ValueError("Model membutuhkan band B12, tetapi file B12 tidak ditemukan di dalam ZIP.")

    meta_acuan = bundle["meta_acuan"]
    params = bundle["params"]
    jenis_ft = meta_acuan["filter"][0]
    par_ft = eval(meta_acuan["filter"][1]) if isinstance(meta_acuan["filter"][1], str) else meta_acuan["filter"][1]

    # Tahap 1: Filter Spasial & Ruang Warna HSV
    bands_f = {k: terapkan_filter(v, jenis_ft, par_ft) for k, v in bands.items()}
    rgb = np.clip(np.dstack([bands["B04"], bands["B03"], bands["B02"]]) / params["rgb_gain"], 0.0, 1.0).astype(np.float32)
    hsv = color.rgb2hsv(rgb).astype(np.float32)

    # Tahap 2: MNDWI, NDVI-Otsu (ambang acuan), & Zona Pesisir 300 m
    ndvi = ((bands_f["B08"] - bands_f["B04"]) / (bands_f["B08"] + bands_f["B04"] + 1e-9)).astype(np.float32)
    mndwi = (bands_f["B03"] - bands_f["B11"]) / (bands_f["B03"] + bands_f["B11"] + 1e-9)
    air = morphology.remove_small_objects((mndwi > 0) & valid, params["min_obj_air"])
    zona = ndi.distance_transform_edt(~air) * grid["res"] <= params["coast_buffer_m"] if air.any() else np.ones_like(valid, dtype=bool)

    thr_acuan = float(meta_acuan["ambang_otsu"])
    veg = (ndvi > thr_acuan) & valid & ~air
    veg_pesisir = veg & zona if params.get("pakai_zona_pesisir", True) else veg

    # Tahap 3: Morfologi Kandidat
    kandidat, tepi, n_patch_kand = penyempurnaan_morfologi(veg_pesisir, valid, min_patch=params["min_patch"])

    # Tahap 4: Ekstraksi 15 Ciri (11 Spektral/Warna + 4 GLCM NIR) & Prediksi SVM
    wilayah = valid & kandidat
    H, W = valid.shape
    pred_mentah = np.zeros((H, W), dtype=bool)
    pred_mask = np.zeros((H, W), dtype=bool)

    if np.any(wilayah):
        nama_sp = ["B02", "B03", "B04", "B08", "B11"] + (["B12"] if "B12" in bands_f else [])
        ndwi = (bands_f["B03"] - bands_f["B08"]) / (bands_f["B03"] + bands_f["B08"] + 1e-9)
        gl = hitung_glcm_nir(bands_f["B08"])
        fitur_stack = np.dstack(
            [bands_f[b] for b in nama_sp]
            + [ndvi, ndwi, hsv[..., 0], hsv[..., 1], hsv[..., 2]]
            + [gl["contrast"], gl["homogeneity"], gl["energy"], gl["correlation"]]
        ).astype(np.float32)

        idx = np.flatnonzero(wilayah.ravel())
        flat = fitur_stack.reshape(-1, fitur_stack.shape[2])
        kol_akhir = bundle["kol_akhir"]
        pred_flat = np.zeros(H * W, dtype=np.uint8)
        for a in range(0, len(idx), 150000):
            ix = idx[a : a + 150000]
            pred_flat[ix] = bundle["model"].predict(flat[ix][:, kol_akhir]).astype(np.uint8)
        pred_mentah = (pred_flat.reshape(H, W) == 1) & wilayah
        pred_mask, _, _ = penyempurnaan_morfologi(pred_mentah, valid, min_patch=params["min_patch"])

    _, n_patch_akhir = ndi.label(pred_mask)
    px_ha = (grid["res"] ** 2) / 1e4
    valid_pct = float(valid.mean() * 100.0)
    luas_kandidat_ha = float(kandidat.sum() * px_ha)
    luas_mangrove_ha = float(pred_mask.sum() * px_ha)
    luas_non_mangrove_ha = max(0.0, luas_kandidat_ha - luas_mangrove_ha)

    # Stretch RGB 2-98% untuk visualisasi
    rgb_vis = np.zeros_like(rgb)
    if np.any(valid):
        for i in range(3):
            vals = rgb[..., i][valid]
            lo, hi = np.percentile(vals, (2, 98))
            rgb_vis[..., i] = np.clip((rgb[..., i] - lo) / (hi - lo + 1e-9), 0.0, 1.0)

    df_patch = rangkum_patch_tabel(pred_mask, ndvi, grid)

    return {
        "grid": grid,
        "rgb_vis": rgb_vis,
        "ndvi": ndvi,
        "air": air,
        "zona": zona,
        "valid": valid,
        "kandidat": kandidat,
        "tepi": tepi,
        "pred_mentah": pred_mentah,
        "pred_mask": pred_mask,
        "ambang_otsu": thr_acuan,
        "awan_pct": awan_pct,
        "valid_pct": valid_pct,
        "luas_air_ha": float(air.sum() * px_ha),
        "luas_kandidat_ha": luas_kandidat_ha,
        "luas_mangrove_ha": luas_mangrove_ha,
        "luas_non_mangrove_ha": luas_non_mangrove_ha,
        "n_patch_kand": int(n_patch_kand),
        "n_patch": int(n_patch_akhir),
        "df_patch": df_patch,
    }


# ------------------------------------------------------------------
# SIDEBAR NAVIGASI
# ------------------------------------------------------------------
st.sidebar.title("🌿 Mangrove Teluk Kendari")
st.sidebar.caption("Pipeline PCD & Machine Learning (2017–2026) — Kelompok 13")
menu = st.sidebar.radio(
    "Pilih Halaman:",
    [
        "1. Ringkasan & Tren Spasial-Temporal",
        "2. Evaluasi Model & Seleksi Ciri",
        "3. Kualitas Citra & Segmentasi Otsu",
        "4. Prediksi Citra Sentinel-2 Baru (Live)",
    ],
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Arsitektur Model:**\n"
    "- Pra-pemrosesan: Filter Bilateral `(5, 0.1, 3)`\n"
    "- Segmentasi: MNDWI + NDVI-Otsu + Morfologi\n"
    "- Klasifikasi: **SVM (RBF)** + **15 Ciri (Warna & GLCM NIR)**"
)

# ------------------------------------------------------------------
# HALAMAN 1: RINGKASAN & TREN SPASIAL-TEMPORAL
# ------------------------------------------------------------------
if menu == "1. Ringkasan & Tren Spasial-Temporal":
    st.title("📊 Dashboard Pemantauan Ekosistem Mangrove Teluk Kendari (2017–2026)")
    st.markdown(
        "Analisis berbasis citra satelit multispektral **Sentinel-2 (10 m)** menggunakan kombinasi "
        "**Filter Bilateral**, **Segmentasi NDVI-Otsu**, dan **Support Vector Machine (SVM) berbasis Tekstur GLCM**."
    )

    df_tahun = load_csv("tabel_luas_per_tahun.csv")
    df_17_26 = load_csv("tabel_2017_2026.csv")
    df_20_26 = load_csv("tabel_2020_2026.csv")
    df_berurutan = load_csv("perubahan_berurutan_tren.csv")
    df_kumulatif = load_csv("perubahan_kumulatif_tren.csv")

    if df_tahun is not None:
        luas_2017 = float(df_tahun.loc[df_tahun["tahun"] == 2017, "luas_mentah_ha"].values[0])
        luas_2026 = float(df_tahun.loc[df_tahun["tahun"] == 2026, "luas_mentah_ha"].values[0])
        idx_max = df_tahun["luas_mentah_ha"].idxmax()
        th_max = int(df_tahun.loc[idx_max, "tahun"])
        luas_max = float(df_tahun.loc[idx_max, "luas_mentah_ha"])
        selisih_17_26 = luas_2026 - luas_2017

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Luas Mangrove 2017", f"{luas_2017:.2f} ha", "Baseline Awal")
        c2.metric(f"Luas Puncak ({th_max})", f"{luas_max:.2f} ha", f"{luas_max - luas_2017:+.2f} ha vs 2017")
        c3.metric("Luas Mangrove 2026", f"{luas_2026:.2f} ha", f"{selisih_17_26:+.2f} ha vs 2017")
        if df_17_26 is not None and "nilai" in df_17_26.columns:
            s_map = df_17_26.set_index(df_17_26.columns[0])["nilai"]
            c4.metric(
                "Perubahan Bersih (2017→2026)",
                f"{float(s_map['selisih_ha']):+.2f} ha ({float(s_map['perubahan_pct']):+.1f}%)",
                f"Area valid bersama {float(s_map['valid_bersama_pct_grid']):.1f}%",
            )
        else:
            c4.metric("Perubahan Bersih (2017→2026)", f"{selisih_17_26:+.2f} ha")

    st.markdown("---")
    col_l, col_r = st.columns([1.35, 1])

    with col_l:
        st.subheader("Tren Luas Mangrove Tahunan (2017–2026)")
        if df_tahun is not None:
            fig, ax = plt.subplots(figsize=(8.5, 4.2))
            utama = df_tahun[df_tahun["pemilihan"] != "cadangan"]
            cadangan = df_tahun[df_tahun["pemilihan"] == "cadangan"]

            ax.plot(df_tahun["tahun"], df_tahun["luas_mentah_ha"], color="#94a3b8", linestyle="--", linewidth=1.2, label="Semua tahun (termasuk bulan cadangan)")
            ax.plot(utama["tahun"], utama["luas_mentah_ha"], color="#0f766e", marker="o", linewidth=2.4, markersize=7, label="Tahun inti (Agustus–September)")
            if len(cadangan) > 0:
                ax.scatter(cadangan["tahun"], cadangan["luas_mentah_ha"], color="#f59e0b", s=85, zorder=5, label="Bulan cadangan (Juli/Oktober)")

            for _, r in df_tahun.iterrows():
                ax.annotate(f"{r['luas_mentah_ha']:.1f}", (r["tahun"], r["luas_mentah_ha"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)

            ax.set_ylabel("Luas Mangrove (ha)")
            ax.set_xlabel("Tahun Akuisisi")
            ax.set_ylim(max(0, df_tahun["luas_mentah_ha"].min() - 35), df_tahun["luas_mentah_ha"].max() + 35)
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.legend(loc="upper left", fontsize=8.5)
            st.pyplot(fig)

    with col_r:
        st.subheader("Komposisi Perubahan Bersih")
        tab_p1, tab_p2 = st.tabs(["2017 → 2026 (10 Tahun)", "2020 → 2026 (Pasca-Acuan)"])
        with tab_p1:
            if df_17_26 is not None:
                s1 = df_17_26.set_index(df_17_26.columns[0])["nilai"]
                vals = [float(s1["tetap_ha"]), float(s1["loss_ha"]), float(s1["gain_ha"])]
                fig1, ax1 = plt.subplots(figsize=(5.5, 3.8))
                bars = ax1.bar(["Tetap", "Loss (Berkurang)", "Gain (Bertambah)"], vals, color=["#0f766e", "#dc2626", "#2563eb"], width=0.55)
                for b in bars:
                    ax1.annotate(f"{b.get_height():.2f} ha", (b.get_x() + b.get_width() / 2, b.get_height()), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=9, fontweight="bold")
                ax1.set_ylabel("Luas (ha)")
                ax1.set_ylim(0, max(vals) * 1.22)
                ax1.grid(axis="y", linestyle=":", alpha=0.5)
                st.pyplot(fig1)
        with tab_p2:
            if df_20_26 is not None:
                s2 = df_20_26.set_index(df_20_26.columns[0])["nilai"]
                vals = [float(s2["tetap_ha"]), float(s2["loss_ha"]), float(s2["gain_ha"])]
                fig2, ax2 = plt.subplots(figsize=(5.5, 3.8))
                bars = ax2.bar(["Tetap", "Loss (Berkurang)", "Gain (Bertambah)"], vals, color=["#0f766e", "#dc2626", "#2563eb"], width=0.55)
                for b in bars:
                    ax2.annotate(f"{b.get_height():.2f} ha", (b.get_x() + b.get_width() / 2, b.get_height()), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=9, fontweight="bold")
                ax2.set_ylabel("Luas (ha)")
                ax2.set_ylim(0, max(vals) * 1.22)
                ax2.grid(axis="y", linestyle=":", alpha=0.5)
                st.pyplot(fig2)

    st.markdown("---")
    c_b1, c_b2 = st.columns(2)
    with c_b1:
        st.subheader("Dinamika Loss & Gain Antar-Pasangan Tahun Inti")
        if df_berurutan is not None:
            fig3, ax3 = plt.subplots(figsize=(7, 3.8))
            labels = [f"{int(r['dari'])}-{int(r['ke'])}" for _, r in df_berurutan.iterrows()]
            x = np.arange(len(labels))
            w = 0.36
            ax3.bar(x - w / 2, df_berurutan["loss_ha"], width=w, color="#dc2626", label="Loss (ha)")
            ax3.bar(x + w / 2, df_berurutan["gain_ha"], width=w, color="#2563eb", label="Gain (ha)")
            ax3.set_xticks(x)
            ax3.set_xticklabels(labels, rotation=20)
            ax3.set_ylabel("Luas (ha)")
            ax3.grid(axis="y", linestyle=":", alpha=0.5)
            ax3.legend()
            st.pyplot(fig3)

    with c_b2:
        st.subheader("Perubahan Kumulatif terhadap Baseline 2017")
        if df_kumulatif is not None:
            fig4, ax4 = plt.subplots(figsize=(7, 3.8))
            bersih = df_kumulatif["gain_ha"] - df_kumulatif["loss_ha"]
            ax4.plot(df_kumulatif["ke"], df_kumulatif["loss_ha"], marker="s", color="#dc2626", linewidth=2, label="Kumulatif Loss")
            ax4.plot(df_kumulatif["ke"], df_kumulatif["gain_ha"], marker="^", color="#2563eb", linewidth=2, label="Kumulatif Gain")
            ax4.plot(df_kumulatif["ke"], bersih, marker="o", color="#0f766e", linewidth=2.2, linestyle="--", label="Perubahan Bersih (Gain - Loss)")
            ax4.axhline(0, color="black", linewidth=0.8, alpha=0.5)
            ax4.set_xlabel("Tahun")
            ax4.set_ylabel("Luas (ha)")
            ax4.grid(True, linestyle=":", alpha=0.5)
            ax4.legend()
            st.pyplot(fig4)

    if (ASSETS_DIR / "perubahan_2017_2026.png").exists():
        st.subheader("Peta Spasial Perubahan Tutupan Mangrove (2017 → 2026)")
        st.image(str(ASSETS_DIR / "perubahan_2017_2026.png"), use_container_width=True)

    if df_tahun is not None:
        with st.expander("Lihat Tabel Rekapitulasi Luas Tahunan (2017–2026)"):
            st.dataframe(df_tahun, use_container_width=True)

# ------------------------------------------------------------------
# HALAMAN 2: EVALUASI MODEL & SELEKSI CIRI
# ------------------------------------------------------------------
elif menu == "2. Evaluasi Model & Seleksi Ciri":
    st.title("🤖 Evaluasi Model Klasifikasi & Analisis Ciri Spektral-Tekstur")

    df_metode = load_csv("tabel_evaluasi_perbandingan_metode.csv")
    df_ciri = load_csv("tabel_ciri_pembeda.csv")
    df_eval_thn = load_csv("tabel_evaluasi_per_tahun.csv")
    df_gmw = load_csv("tabel_luas_mangrove_semua_tahun.csv")

    col1, col2 = st.columns([1, 1.2])
    with col1:
        st.subheader("Perbandingan SVM vs k-NN (Validasi Silang Blok Spasial)")
        if df_metode is not None:
            st.dataframe(df_metode, use_container_width=True)
            fig, ax = plt.subplots(figsize=(6.5, 3.8))
            labels = [f"{r['Metode']}\n({r['Ciri']})" for _, r in df_metode.iterrows()]
            x = np.arange(len(labels))
            ax.bar(x - 0.18, df_metode["F1"] * 100, width=0.35, color="#0f766e", label="F1-Score (%)")
            ax.bar(x + 0.18, df_metode["IoU"] * 100, width=0.35, color="#0284c7", label="IoU (%)")
            ax.set_ylim(max(0, min(df_metode["IoU"].min(), df_metode["F1"].min()) * 100 - 5), 100.5)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8.5)
            ax.set_ylabel("Persentase (%)")
            ax.grid(axis="y", linestyle=":", alpha=0.5)
            ax.legend()
            st.pyplot(fig)

    with col2:
        st.subheader("Peringkat 15 Ciri Pembeda (Skor Fisher)")
        if df_ciri is not None:
            df_c_sorted = df_ciri.sort_values("Fisher", ascending=True)
            fig2, ax2 = plt.subplots(figsize=(7.5, 4.8))
            colors = ["#0284c7" if "GLCM" in c else "#0f766e" for c in df_c_sorted["Ciri"]]
            ax2.barh(df_c_sorted["Ciri"], df_c_sorted["Fisher"], color=colors)
            ax2.set_xlabel("Skor Fisher (Daya Pisah Kelas)")
            ax2.grid(axis="x", linestyle=":", alpha=0.5)
            st.pyplot(fig2)

    st.markdown("---")
    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Stabilitas Akurasi Lintas Tahun (Spasial CV)")
        if df_eval_thn is not None:
            fig3, ax3 = plt.subplots(figsize=(7, 3.8))
            ax3.plot(df_eval_thn["Tahun"], df_eval_thn["Akurasi"] * 100, marker="o", color="#0f766e", linewidth=2, label="Akurasi (%)")
            ax3.plot(df_eval_thn["Tahun"], df_eval_thn["IoU"] * 100, marker="s", color="#f59e0b", linewidth=2, label="IoU (%)")
            ax3.set_ylim(85, 100.5)
            ax3.set_ylabel("Persentase (%)")
            ax3.grid(True, linestyle=":", alpha=0.5)
            ax3.legend()
            st.pyplot(fig3)

    with c4:
        st.subheader("Kesesuaian Terhadap Global Mangrove Watch (GMW)")
        if df_gmw is not None:
            sub_gmw = df_gmw[df_gmw["Tahun"] <= 2025]
            fig4, ax4 = plt.subplots(figsize=(7, 3.8))
            ax4.plot(sub_gmw["Tahun"], sub_gmw["Presisi_toleransi"] * 100, marker="o", color="#0f766e", linewidth=2, label="Presisi Toleransi 30m (%)")
            ax4.plot(sub_gmw["Tahun"], sub_gmw["F1"] * 100, marker="^", color="#2563eb", linewidth=2, label="F1-Score Piksel (%)")
            ax4.set_ylim(60, 103)
            ax4.set_ylabel("Persentase (%)")
            ax4.grid(True, linestyle=":", alpha=0.5)
            ax4.legend()
            st.pyplot(fig4)

    col_img1, col_img2 = st.columns(2)
    with col_img1:
        if (ASSETS_DIR / "confusion_matrix.png").exists():
            st.image(str(ASSETS_DIR / "confusion_matrix.png"), caption="Confusion Matrix SVM + GLCM", use_container_width=True)
    with col_img2:
        if (ASSETS_DIR / "montase_mangrove_semua_tahun.png").exists():
            st.image(str(ASSETS_DIR / "montase_mangrove_semua_tahun.png"), caption="Montase Peta Klasifikasi Mangrove (2017–2026)", use_container_width=True)

# ------------------------------------------------------------------
# HALAMAN 3: KUALITAS CITRA & SEGMENTASI OTSU
# ------------------------------------------------------------------
elif menu == "3. Kualitas Citra & Segmentasi Otsu":
    st.title("🛰️ Evaluasi Filter Spasial & Segmentasi NDVI-Otsu")

    df_psnr = load_csv("tabel_psnr.csv")
    df_series = load_csv("ringkasan_series.csv")

    col1, col2 = st.columns([1.1, 1])
    with col1:
        st.subheader("Perbandingan Filter Spasial pada Citra Acuan (2020)")
        if df_psnr is not None:
            fig, ax = plt.subplots(figsize=(7.5, 4.2))
            labels = [f"{r['filter']} {r['parameter']}" for _, r in df_psnr.iterrows()]
            colors = ["#0f766e" if r["filter"] == "bilateral" and "5, 0.1, 3" in str(r["parameter"]) else "#64748b" for _, r in df_psnr.iterrows()]
            ax.barh(labels, df_psnr["PSNR_dB"], color=colors)
            ax.set_xlabel("PSNR (dB) — Lebih tinggi lebih baik")
            ax.set_xlim(20, 38)
            ax.grid(axis="x", linestyle=":", alpha=0.5)
            st.pyplot(fig)

    with col2:
        st.subheader("Tabel Metrik PSNR & SSIM")
        if df_psnr is not None:
            st.dataframe(df_psnr, use_container_width=True)

    if (ASSETS_DIR / "ringkasan_series.png").exists():
        st.subheader("Dinamika Tutupan Awan, Ambang Otsu, dan Kandidat Vegetasi (2017–2026)")
        st.image(str(ASSETS_DIR / "ringkasan_series.png"), use_container_width=True)

# ------------------------------------------------------------------
# HALAMAN 4: PREDIKSI CITRA SENTINEL-2 BARU (LIVE INFERENCE)
# ------------------------------------------------------------------
elif menu == "4. Prediksi Citra Sentinel-2 Baru (Live)":
    st.title("🔬 Prediksi Tutupan Mangrove Citra Sentinel-2 Baru")
    st.markdown(
        "Unggah file **`.zip`** hasil unduhan Sentinel-2 (berisi band `B02, B03, B04, B08, B11, B12` dan `SCL`) "
        "untuk menjalankan pipeline klasifikasi **SVM + GLCM** secara langsung."
    )

    bundle, grid_ref = load_assets()
    if bundle is None:
        st.error("File model `assets/model_mangrove_streamlit.joblib` belum ditemukan di folder repositori.")
    else:
        uploaded_zip = st.file_uploader("Unggah Paket Citra Sentinel-2 (.zip)", type=["zip"])
        if uploaded_zip is not None:
            with st.spinner("Menjalankan Reprojection → Dekode SCL → Filter Bilateral → MNDWI & NDVI-Otsu → GLCM NIR → Prediksi SVM..."):
                try:
                    hasil = jalankan_inferensi_baru(uploaded_zip.read(), bundle, grid_ref)

                    # 1. Banner Status & Interpretasi Kualitas Citra Otomatis
                    if hasil["valid_pct"] < 1.0:
                        st.error(
                            f"⚠️ **Citra Tertutup Awan Penuh ({hasil['awan_pct']:.1f}% awan):** "
                            "Hampir tidak ada piksel daratan valid yang dapat dianalisis."
                        )
                    elif hasil["valid_pct"] < 85.0:
                        st.warning(
                            f"⚠️ **Peringatan Kualitas Citra (Piksel Valid {hasil['valid_pct']:.1f}% | Awan {hasil['awan_pct']:.1f}%):** "
                            "Sebagian wilayah tertutup awan sehingga estimasi luas di bawah ini hanya mencakup area yang bebas awan."
                        )
                    else:
                        st.success(
                            f"✅ **Klasifikasi Selesai & Citra Layak Analisis (Piksel Valid {hasil['valid_pct']:.1f}% | Awan {hasil['awan_pct']:.1f}%):** "
                            "Tutupan awan berada di bawah batas toleransi 15%."
                        )

                    # 2. Kartu Metrik Utama
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric(
                        "Luas Mangrove Akhir (SVM)",
                        f"{hasil['luas_mangrove_ha']:.2f} ha",
                        f"{hasil['n_patch']} hamparan utama",
                    )
                    m2.metric(
                        "Kandidat Vegetasi Pesisir",
                        f"{hasil['luas_kandidat_ha']:.2f} ha",
                        f"-{hasil['luas_non_mangrove_ha']:.2f} ha disaring SVM",
                    )
                    m3.metric(
                        "Ambang NDVI-Otsu Acuan",
                        f"{hasil['ambang_otsu']:.3f}",
                        "Dikunci dari tahun acuan 2020",
                    )
                    m4.metric(
                        "Piksel Valid Bebas Awan",
                        f"{hasil['valid_pct']:.1f}%",
                        f"Awan SCL: {hasil['awan_pct']:.1f}%",
                    )

                    # 3. Interpretasi Otomatis Hasil untuk Presentasi / Penguji
                    rasio_mangrove = (
                        100.0 * hasil["luas_mangrove_ha"] / max(hasil["luas_kandidat_ha"], 1e-6)
                        if hasil["luas_kandidat_ha"] > 0 else 0.0
                    )
                    st.info(
                        f"**💡 Interpretasi Otomatis Hasil Deteksi:**\n"
                        f"- Dari total **{hasil['luas_kandidat_ha']:.2f} ha** vegetasi hijau di zona pesisir 300 m (hasil segmentasi NDVI-Otsu), "
                        f"model **SVM + Tekstur GLCM** mengidentifikasi **{hasil['luas_mangrove_ha']:.2f} ha ({rasio_mangrove:.1f}%)** sebagai **mangrove sejati**, "
                        f"sedangkan **{hasil['luas_non_mangrove_ha']:.2f} ha** lainnya disaring keluar karena merupakan vegetasi darat non-mangrove (kebun/semak pesisir).\n"
                        f"- Setelah penyaringan morfologi (*opening–closing* & eliminasi fragmen **< 2 ha**), ekosistem mangrove terbagi menjadi **{hasil['n_patch']} hamparan (*patch*)** terhubung."
                    )

                    # 4. Tab Visualisasi Tahapan Pipeline (Step-by-Step)
                    st.subheader("Visualisasi Bertahap Pipeline Pengolahan Citra Digital")
                    tab_ringkas, tab_tahap12, tab_tahap34 = st.tabs([
                        "📌 Ringkasan 4 Panel Utama",
                        "🛰️ Tahap 1 & 2: Citra RGB, Peta NDVI, & Mask Air MNDWI",
                        "🔬 Tahap 3 & 4: Morfologi, Tepi Canny, & Komparasi Segmentasi",
                    ])

                    ov = hasil["rgb_vis"].copy()
                    ov[hasil["pred_mask"]] = 0.5 * ov[hasil["pred_mask"]] + 0.5 * np.array([0.0, 1.0, 0.0])

                    with tab_ringkas:
                        fig1, axes1 = plt.subplots(2, 2, figsize=(15, 8.5))
                        panels1 = [
                            (hasil["rgb_vis"], "1. Citra Satelit True Color (Stretch 2–98%)", None),
                            (hasil["kandidat"], f"2. Kandidat Vegetasi Pesisir ({hasil['luas_kandidat_ha']:.2f} ha | {hasil['n_patch_kand']} patch)", "gray"),
                            (hasil["tepi"], "3. Deteksi Batas Kanopi (Tepi Canny)", "gray"),
                            (ov, f"4. Hasil Akhir Mangrove SVM ({hasil['luas_mangrove_ha']:.2f} ha | {hasil['n_patch']} patch)", None),
                        ]
                        for ax, (im, judul, cmap) in zip(axes1.ravel(), panels1):
                            ax.imshow(im, cmap=cmap, interpolation="nearest")
                            ax.set_title(judul, fontsize=10.5, fontweight="bold")
                            ax.axis("off")
                        plt.tight_layout()
                        st.pyplot(fig1)

                        # Simpan figure ke buffer PNG untuk tombol download
                        buf_png = io.BytesIO()
                        fig1.savefig(buf_png, format="png", dpi=300, bbox_inches="tight")
                        buf_png.seek(0)

                    with tab_tahap12:
                        fig2, axes2 = plt.subplots(1, 3, figsize=(16, 4.8))
                        axes2[0].imshow(hasil["rgb_vis"])
                        axes2[0].set_title("Tahap 1: RGB Terfilter Bilateral")
                        axes2[0].axis("off")

                        im_ndvi = axes2[1].imshow(np.where(hasil["valid"], hasil["ndvi"], np.nan), cmap="RdYlGn", vmin=-0.2, vmax=0.9)
                        axes2[1].set_title(f"Tahap 2: Indeks Kehijauan NDVI (Ambang > {hasil['ambang_otsu']:.3f})")
                        axes2[1].axis("off")
                        plt.colorbar(im_ndvi, ax=axes2[1], fraction=0.035, label="NDVI")

                        mask_air_zona = np.zeros((*hasil["valid"].shape, 3), dtype=np.float32)
                        mask_air_zona[hasil["zona"]] = [0.85, 0.92, 0.85]
                        mask_air_zona[hasil["air"]] = [0.05, 0.45, 0.85]
                        axes2[2].imshow(mask_air_zona)
                        axes2[2].set_title("Tahap 2: Badan Air MNDWI (Biru) & Zona Pesisir 300m (Hijau Muda)")
                        axes2[2].axis("off")
                        plt.tight_layout()
                        st.pyplot(fig2)

                    with tab_tahap34:
                        fig3, axes3 = plt.subplots(1, 2, figsize=(15, 5.2))
                        komp = hasil["rgb_vis"].copy()
                        saring_out = hasil["kandidat"] & ~hasil["pred_mask"]
                        komp[saring_out] = 0.45 * komp[saring_out] + 0.55 * np.array([1.0, 0.25, 0.25])
                        komp[hasil["pred_mask"]] = 0.45 * komp[hasil["pred_mask"]] + 0.55 * np.array([0.0, 1.0, 0.0])
                        axes3[0].imshow(komp)
                        axes3[0].set_title("Perbandingan: Hijau = Mangrove (SVM) | Merah = Non-Mangrove Tersaring")
                        axes3[0].axis("off")

                        lbl_map, _ = ndi.label(hasil["pred_mask"])
                        axes3[1].imshow(np.ma.masked_where(lbl_map == 0, lbl_map), cmap="tab20", interpolation="nearest")
                        axes3[1].set_facecolor("#111827")
                        axes3[1].set_title(f"Pelabelan Hamparan Terhubung ({hasil['n_patch']} Patch ≥ 2 ha)")
                        axes3[1].axis("off")
                        plt.tight_layout()
                        st.pyplot(fig3)

                    # 5. Glosarium Singkat Istilah Teknis untuk Presentasi
                    with st.expander("📖 Penjelasan Singkat Istilah & Tahapan (Panduan Presentasi)"):
                        st.markdown(
                            """
                            - **Dekode SCL (*Scene Classification Layer*):** Lapisan bawaan Sentinel-2 yang otomatis mendeteksi awan tebal, awan tipis (*cirrus*), dan bayangan awan agar piksel berawan tidak ikut dihitung.
                            - **Filter Bilateral `(5, 0.1, 3)`:** Filter penghalus derau (*noise*) yang tetap menjaga ketajaman batas tepi antara kanopi mangrove, tambak, dan badan air.
                            - **MNDWI (*Modified Normalized Difference Water Index*):** Indeks spektral berbasis band hijau (`B03`) dan SWIR (`B11`) untuk memisahkan perairan teluk dan tambak dari daratan.
                            - **NDVI-Otsu & Buffer Pesisir 300 m:** Menyeleksi vegetasi hijau rapat yang berada dalam radius maksimal 300 meter dari garis air sebagai kandidat awal mangrove.
                            - **Operasi Morfologi (*Opening–Closing* & Filter `< 2 ha`):** Membersihkan bintik-bintik *noise* kecil dan menutup celah kosong di dalam kanopi hutan mangrove.
                            - **Deteksi Tepi Canny:** Mengekstrak garis kontur batas luar kanopi mangrove untuk memverifikasi bentuk geometri hamparan.
                            - **Klasifikasi SVM + Tekstur GLCM NIR:** Membedakan mangrove sejati dari vegetasi darat biasa (kebun/semak) menggunakan 11 ciri warna/spektral dan 4 ciri tekstur permukaan kanopi pada kanal inframerah dekat (`B08`).
                            """
                        )

                    # 6. Tabel Rincian Setiap Hamparan (Patch) Mangrove
                    st.subheader("📋 Rincian Luas & Koordinat Setiap Hamparan (Patch) Mangrove")
                    df_patch = hasil["df_patch"]
                    if len(df_patch) > 0:
                        st.dataframe(df_patch, use_container_width=True)
                    else:
                        st.info("Tidak ada hamparan mangrove ≥ 2 ha yang terdeteksi pada citra ini.")

                    # 7. Tombol Unduh Hasil Analisis (PNG & CSV)
                    st.subheader("⬇️ Unduh Hasil Klasifikasi")
                    dl1, dl2 = st.columns(2)
                    with dl1:
                        st.download_button(
                            label="🖼️ Unduh Peta Ringkasan (PNG 300 DPI)",
                            data=buf_png.getvalue(),
                            file_name="hasil_prediksi_mangrove_kendari.png",
                            mime="image/png",
                            use_container_width=True,
                        )
                    with dl2:
                        csv_bytes = df_patch.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="📊 Unduh Tabel Rincian Patch (CSV)",
                            data=csv_bytes,
                            file_name="rincian_patch_mangrove.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )

                except Exception as e:
                    st.error(f"Gagal memproses citra: {e}")
