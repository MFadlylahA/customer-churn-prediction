import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib
import io
import textwrap
import os

from pathlib import Path
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# =====================================
# 1. CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.markdown("""

<style>

/* Main background */
.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #111827;
}

/* Main title */
h1, h2, h3 {
    color: #F1F5F9 !important;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #172235;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #26364D;
}

/* Buttons */
.stButton button,
.stFormSubmitButton button {
    background-color: #0891B2;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: bold;
}

/* Input fields */
div[data-baseweb="select"],
div[data-baseweb="input"] {
    border-radius: 8px;
}


/* SIDEBAR NAVIGATION IMPROVEMENT */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #111827 0%,
        #0b1220 100%
    );
    border-right: 1px solid #263449;
}

/* Sidebar title */
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #f1f5f9 !important;
    font-weight: 700;
}

/* Navigation spacing */
[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 10px;
}

/* Navigation items */
[data-testid="stSidebar"] [role="radiogroup"] label {
    background: rgba(30, 41, 59, 0.35);
    border: 1px solid transparent;
    border-radius: 9px;
    padding: 10px 12px;
    transition: all 0.2s ease;
}

/* Hover */
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(34, 211, 238, 0.10);
    border-color: rgba(34, 211, 238, 0.35);
}

/* Active menu */
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: rgba(8, 145, 178, 0.20);
    border: 1px solid rgba(34, 211, 238, 0.50);
}

/* Radio accent */
[data-testid="stSidebar"] input[type="radio"] {
    accent-color: #22d3ee;
}

/* Sidebar divider */
[data-testid="stSidebar"] hr {
    border-color: rgba(148, 163, 184, 0.18);
}

/* Footer */
.sidebar-footer {
    color: #94a3b8;
    font-size: 12px;
    line-height: 1.9;
}


/* =====================================
   CUSTOM SIDEBAR BUTTON NAVIGATION
===================================== */

/* Semua tombol navigasi */
[data-testid="stSidebar"] div.stButton > button {
    background: transparent !important;
    color: #cbd5e1 !important;
    border: 1px solid transparent !important;
    border-radius: 8px !important;

    height: 38px !important;
    min-height: 38px !important;

    padding: 0 12px !important;
    margin-bottom: 3px !important;

    font-size: 13px !important;
    font-weight: 500 !important;

    text-align: left !important;
    justify-content: flex-start !important;

    box-shadow: none !important;
    transition: all 0.2s ease;
}

/* Hover tombol */
[data-testid="stSidebar"] div.stButton > button:hover {
    background: #202b3d !important;
    border-color: #334155 !important;
    color: #ffffff !important;
}

/* Menu aktif */
[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
    background: #303846 !important;
    border: 1px solid #3b4657 !important;
    color: #ffffff !important;
    font-weight: 600 !important;
}

/* Hilangkan efek fokus berlebihan */
[data-testid="stSidebar"] div.stButton > button:focus {
    box-shadow: none !important;
}

/* Sembunyikan tombol Share, Fork, Star, Edit, dan GitHub */
div[data-testid="stToolbarActions"] {
    display: none !important;
}

</style>
""", unsafe_allow_html=True)

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "churn_model.pkl"
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

feature_labels = {
    "gender": "Jenis Kelamin",
    "SeniorCitizen": "Pelanggan Senior",
    "Partner": "Memiliki Pasangan",
    "Dependents": "Memiliki Tanggungan",
    "tenure": "Lama Berlangganan (Bulan)",
    "PhoneService": "Layanan Telepon",
    "MultipleLines": "Beberapa Saluran Telepon",
    "InternetService": "Jenis Internet",
    "OnlineSecurity": "Keamanan Online",
    "OnlineBackup": "Cadangan Online",
    "DeviceProtection": "Perlindungan Perangkat",
    "TechSupport": "Dukungan Teknis",
    "StreamingTV": "Layanan Streaming TV",
    "StreamingMovies": "Layanan Streaming Film",
    "Contract": "Jenis Kontrak",
    "PaperlessBilling": "Tagihan Elektronik",
    "PaymentMethod": "Metode Pembayaran",
    "MonthlyCharges": "Biaya Bulanan",
    "TotalCharges": "Total Biaya"
}

# Terjemahan pilihan kontrak
contract_labels = {
    "Month-to-month": "Bulanan",
    "One year": "1 Tahun",
    "Two year": "2 Tahun"
}

# Terjemahan metode pembayaran
payment_labels = {
    "Electronic check": "Cek Elektronik",
    "Mailed check": "Cek melalui Pos",
    "Bank transfer (automatic)": "Transfer Bank Otomatis",
    "Credit card (automatic)": "Kartu Kredit Otomatis"
}

# =====================================
# 2. LOAD DATA AND MODEL
# =====================================

@st.cache_resource
def load_resources():

    df = pd.read_csv(DATA_PATH)

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    ).fillna(0)

    model = joblib.load(MODEL_PATH)

    return df, model


if not MODEL_PATH.exists():
    st.error("Model tidak ditemukan. Periksa folder models.")
    st.stop()

if not DATA_PATH.exists():
    st.error("Dataset tidak ditemukan. Periksa folder data.")
    st.stop()

df, model = load_resources()

# =====================================
# 3. PREPARE DATA FOR SHAP
# =====================================

@st.cache_resource
def load_shap_explainer():

    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    X_train, _, _, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    X_background = preprocessor.transform(X_train)

    if hasattr(X_background, "toarray"):
        X_background = X_background.toarray()

    # Background sampling
    rng = np.random.default_rng(42)

    indices = rng.choice(
        len(X_background),
        size=min(100, len(X_background)),
        replace=False
    )

    background = X_background[indices]

    explainer = shap.LinearExplainer(
        classifier,
        background
    )

    return explainer, preprocessor


explainer, preprocessor = load_shap_explainer()

# =====================================
# 4. SIDEBAR
# =====================================
if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

with st.sidebar:

    st.markdown("""
        <h2 style="margin-bottom:5px;">
            <span style="color:#22d3ee;">✦</span>
            Churn Analytics
        </h2>
        <p style="color:#94a3b8; font-size:12px;">
            Machine Learning Dashboard
        </p>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### Navigation")

    # Custom navigation menu
    navigation = {
        "Dashboard": "📊",
        "Customer Prediction": "🎯",
        "Model Performance": "📈"
    }

    for page_name, page_icon in navigation.items():

        active = st.session_state.page == page_name

        if st.button(
            f"{page_icon}  {page_name}",
            key=f"nav_{page_name}",
            use_container_width=True,
            type="primary" if active else "secondary"
        ):
            st.session_state.page = page_name
            st.rerun()

    page = st.session_state.page

# =====================================
# 5. DASHBOARD
# =====================================

if page == "Dashboard":

    st.title("📊 Dashboard Analisis Pelanggan")
    st.caption(
        "Analisis perilaku pelanggan dan risiko berhenti berlangganan"
    )

    # =================================
    # 5.1 KPI / STATISTIK
    # =================================

    total_customers = len(df)

    churn_customers = (
        df["Churn"] == "Yes"
    ).sum()

    retained_customers = (
        df["Churn"] == "No"
    ).sum()

    churn_rate = (
        churn_customers / total_customers * 100
        if total_customers > 0 else 0
    )


    st.markdown("""
        <h3 style="margin-bottom:18px;">
            Ringkasan Pelanggan
        </h3>
    """, unsafe_allow_html=True)

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    kpi_style = """
        background: linear-gradient(145deg, #192438, #172033);
        border: 1px solid #29364b;
        border-radius: 12px;
        padding: 20px 17px;
        min-height: 115px;
    """

    with kpi1:
        st.markdown(f"""
            <div style="{kpi_style}">
                <div style="color:#94a3b8;font-size:13px;">
                    Total Pelanggan
                </div>
                <div style="color:#f8fafc;font-size:29px;
                            font-weight:700;margin-top:10px;">
                    {total_customers:,}
                </div>
            </div>
        """, unsafe_allow_html=True)

    with kpi2:
        st.markdown(f"""
            <div style="{kpi_style}">
                <div style="color:#94a3b8;font-size:13px;">
                    Pelanggan Bertahan
                </div>
                <div style="color:#22c55e;font-size:29px;
                            font-weight:700;margin-top:10px;">
                    {retained_customers:,}
                </div>
            </div>
        """, unsafe_allow_html=True)

    with kpi3:
        st.markdown(f"""
            <div style="{kpi_style}">
                <div style="color:#94a3b8;font-size:13px;">
                    Pelanggan Berhenti
                </div>
                <div style="color:#fb7185;font-size:29px;
                            font-weight:700;margin-top:10px;">
                    {churn_customers:,}
                </div>
            </div>
        """, unsafe_allow_html=True)

    with kpi4:
        st.markdown(f"""
            <div style="{kpi_style}">
                <div style="color:#94a3b8;font-size:13px;">
                    Tingkat Churn
                </div>
                <div style="color:#38bdf8;font-size:29px;
                            font-weight:700;margin-top:10px;">
                    {churn_rate:.2f}%
                </div>
            </div>
        """, unsafe_allow_html=True)



    st.divider()


    # =================================
    # 5.2 DISTRIBUSI PELANGGAN
    # =================================

    st.subheader("Distribusi Status Pelanggan")

    col1, col2 = st.columns([1.1, 1])

    # DONUT CHART
    with col1:

        st.markdown("#### Persentase Status Pelanggan")

        fig, ax = plt.subplots(figsize=(6, 4))

        fig.patch.set_alpha(0)
        ax.set_facecolor("none")

        churn_counts = df["Churn"].value_counts()

        labels = [
            "Bertahan" if x == "No" else "Berhenti"
            for x in churn_counts.index
        ]

        ax.pie(
            churn_counts.values,
            labels=labels,
            autopct="%1.1f%%",
            startangle=90,
            colors=["#2997E5", "#F28C45"],
            pctdistance=0.78,
            textprops={
                "color": "white",
                "fontsize": 10
            },
            wedgeprops={
                "width": 0.42,
                "edgecolor": "#0B1220",
                "linewidth": 2
            }
        )

        # Angka di tengah donut
        ax.text(
            0, 0,
            f"{churn_rate:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontsize=19,
            fontweight="bold"
        )

        buf = io.BytesIO()

        fig.savefig(
            buf,
            format="png",
            transparent=True,
            bbox_inches="tight",
            dpi=200
        )

        buf.seek(0)

        st.image(buf, use_container_width=True)

        plt.close(fig)



        # INFORMASI PELANGGAN
        with col2:

            st.markdown("#### Informasi Pelanggan")

            customer_info = f"""
        <div style="
        background: linear-gradient(145deg, #192438, #172033);
        border: 1px solid #29364b;
        border-radius: 12px;
        padding: 18px;
        margin-top: 5px;
        ">

        <div style="color:#94a3b8;font-size:13px;">
        Total seluruh pelanggan
        </div>

        <div style="color:#f8fafc;font-size:25px;font-weight:700;margin:5px 0 12px;">
        {total_customers:,}
        </div>

        <div style="color:#22c55e;font-size:14px;">
        ● Pelanggan bertahan
        </div>

        <div style="color:#f8fafc;font-size:19px;font-weight:600;margin-bottom:9px;">
        {retained_customers:,}
        </div>

        <div style="color:#fb7185;font-size:14px;">
        ● Pelanggan berhenti
        </div>

        <div style="color:#f8fafc;font-size:19px;font-weight:600;margin-bottom:9px;">
        {churn_customers:,}
        </div>

        <hr style="border-color:#334155;">

        <div style="color:#94a3b8;font-size:13px;">
        Tingkat pelanggan berhenti
        </div>

        <div style="color:#38bdf8;font-size:25px;font-weight:700;margin-top:5px;">
        {churn_rate:.2f}%
        </div>

        </div>
        """

            st.markdown(
                textwrap.dedent(customer_info),
                unsafe_allow_html=True
            )

            st.caption(
                "Proporsi pelanggan yang berhenti menggunakan layanan."
            )


    st.divider()


    # =================================
    # CHURN BERDASARKAN KONTRAK
    # =================================

    st.subheader("Analisis Berdasarkan Jenis Kontrak")

    contract_data = pd.crosstab(
        df["Contract"],
        df["Churn"],
        normalize="index"
    ) * 100

    # Pastikan kedua kategori tersedia
    contract_data = contract_data.reindex(
        columns=["No", "Yes"],
        fill_value=0
    )

    # Terjemahkan nama kontrak
    contract_data = contract_data.rename(
        index={
            "Month-to-month": "Bulanan",
            "One year": "1 Tahun",
            "Two year": "2 Tahun"
        }
    )

    # Buat grafik
    fig, ax = plt.subplots(figsize=(9, 4.5))

    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    x = range(len(contract_data))

    retained = contract_data["No"].values
    churned = contract_data["Yes"].values

    # Bar pelanggan bertahan
    bars1 = ax.bar(
        x,
        retained,
        color="#2997E5",
        label="Bertahan",
        width=0.48
    )

    # Bar pelanggan berhenti
    bars2 = ax.bar(
        x,
        churned,
        bottom=retained,
        color="#F28C45",
        label="Berhenti",
        width=0.48
    )

    # Label persentase di dalam batang
    for i in range(len(contract_data)):

        ax.text(
            i,
            retained[i] / 2,
            f"{retained[i]:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontsize=10,
            fontweight="bold"
        )
        

        if churned[i] > 5:
            # Label di dalam batang oranye
            ax.text(
                i,
                retained[i] + churned[i] / 2,
                f"{churned[i]:.1f}%",
                ha="center",
                va="center",
                color="white",
                fontsize=10,
                fontweight="bold"
            )

        else:
            # Label di atas batang jika segmen terlalu kecil
            ax.text(
                i,
                102,
                f"{churned[i]:.1f}%",
                ha="center",
                va="bottom",
                color="#F28C45",
                fontsize=10,
                fontweight="bold"
            )

    # Tampilan sumbu
    ax.set_xticks(list(x))
    ax.set_xticklabels(
        contract_data.index,
        color="white",
        fontsize=10
    )

    ax.set_ylim(0, 110)

    ax.set_ylabel(
        "Persentase Pelanggan (%)",
        color="white"
    )

    ax.tick_params(
        axis="y",
        colors="#cbd5e1"
    )

    ax.grid(
        axis="y",
        color="#64748b",
        alpha=0.2,
        linestyle="--"
    )

    ax.set_axisbelow(True)

    # Hilangkan garis tepi atas dan kanan
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")

    # Legend
    legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=2,
        frameon=False
    )

    for text_item in legend.get_texts():
        text_item.set_color("white")

    plt.tight_layout()

    # Simpan sebagai gambar transparan
    buf = io.BytesIO()

    fig.savefig(
        buf,
        format="png",
        transparent=True,
        bbox_inches="tight",
        dpi=200
    )

    buf.seek(0)

    st.image(
        buf,
        use_container_width=True
    )

    plt.close(fig)

    st.caption(
        "Grafik membandingkan persentase pelanggan bertahan "
        "dan berhenti pada setiap jenis kontrak."
    )


    # =================================
    # CHURN BERDASARKAN INTERNET
    # =================================

    st.subheader("Analisis Berdasarkan Jenis Internet")

    internet_data = pd.crosstab(
        df["InternetService"],
        df["Churn"],
        normalize="index"
    ) * 100

    # Pastikan kedua kategori tersedia
    internet_data = internet_data.reindex(
        columns=["No", "Yes"],
        fill_value=0
    )

    # Terjemahkan kategori internet
    internet_data = internet_data.rename(
        index={
            "Fiber optic": "Fiber Optik",
            "DSL": "DSL",
            "No": "Tidak Ada"
        }
    )

    # Buat grafik
    fig, ax = plt.subplots(figsize=(9, 4.5))

    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    x = range(len(internet_data))

    retained = internet_data["No"].values
    churned = internet_data["Yes"].values

    # Batang pelanggan bertahan
    ax.bar(
        x,
        retained,
        color="#2997E5",
        label="Bertahan",
        width=0.48
    )

    # Batang pelanggan berhenti
    ax.bar(
        x,
        churned,
        bottom=retained,
        color="#F28C45",
        label="Berhenti",
        width=0.48
    )

    # Label persentase
    for i in range(len(internet_data)):

        ax.text(
            i,
            retained[i] / 2,
            f"{retained[i]:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontsize=10,
            fontweight="bold"
        )

        if churned[i] > 5:

            ax.text(
                i,
                retained[i] + churned[i] / 2,
                f"{churned[i]:.1f}%",
                ha="center",
                va="center",
                color="white",
                fontsize=10,
                fontweight="bold"
            )

        else:

            ax.text(
                i,
                102,
                f"{churned[i]:.1f}%",
                ha="center",
                va="bottom",
                color="#F28C45",
                fontsize=10,
                fontweight="bold"
            )

    # Tampilan sumbu
    ax.set_xticks(list(x))

    ax.set_xticklabels(
        internet_data.index,
        color="white",
        fontsize=10
    )

    ax.set_ylim(0, 110)

    ax.set_ylabel(
        "Persentase Pelanggan (%)",
        color="white"
    )

    ax.tick_params(
        axis="y",
        colors="#cbd5e1"
    )

    ax.grid(
        axis="y",
        color="#64748b",
        alpha=0.2,
        linestyle="--"
    )

    ax.set_axisbelow(True)

    # Hilangkan garis tepi atas dan kanan
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")

    # Legend
    legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=2,
        frameon=False
    )

    for text_item in legend.get_texts():
        text_item.set_color("white")

    plt.tight_layout()

    # Simpan grafik sebagai gambar transparan
    buf = io.BytesIO()

    fig.savefig(
        buf,
        format="png",
        transparent=True,
        bbox_inches="tight",
        dpi=200
    )

    buf.seek(0)

    st.image(
        buf,
        use_container_width=True
    )

    plt.close(fig)

    st.caption(
        "Grafik membandingkan persentase pelanggan bertahan "
        "dan berhenti berdasarkan jenis layanan internet."
    )


    # =================================
    # CHURN BERDASARKAN TENURE
    # =================================

    st.subheader("Analisis Berdasarkan Lama Berlangganan")

    tenure_data = df.copy()

    tenure_data["Kelompok Berlangganan"] = pd.cut(
        tenure_data["tenure"],
        bins=[-1, 12, 24, 36, 48, 60, 72],
        labels=[
            "0-12 Bulan",
            "13-24 Bulan",
            "25-36 Bulan",
            "37-48 Bulan",
            "49-60 Bulan",
            "61-72 Bulan"
        ]
    )

    tenure_order = [
        "0-12 Bulan",
        "13-24 Bulan",
        "25-36 Bulan",
        "37-48 Bulan",
        "49-60 Bulan",
        "61-72 Bulan"
    ]

    tenure_churn = pd.crosstab(
        tenure_data["Kelompok Berlangganan"],
        tenure_data["Churn"],
        normalize="index"
    ) * 100

    tenure_churn = tenure_churn.reindex(
        index=tenure_order,
        columns=["No", "Yes"],
        fill_value=0
    )

    # Buat grafik
    fig, ax = plt.subplots(figsize=(10, 4.8))

    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    x = range(len(tenure_churn))

    retained = tenure_churn["No"].values
    churned = tenure_churn["Yes"].values

    # Batang pelanggan bertahan
    ax.bar(
        x,
        retained,
        color="#2997E5",
        label="Bertahan",
        width=0.55
    )

    # Batang pelanggan berhenti
    ax.bar(
        x,
        churned,
        bottom=retained,
        color="#F28C45",
        label="Berhenti",
        width=0.55
    )

    # Label persentase
    for i in range(len(tenure_churn)):

        if retained[i] > 5:
            ax.text(
                i,
                retained[i] / 2,
                f"{retained[i]:.1f}%",
                ha="center",
                va="center",
                color="white",
                fontsize=9,
                fontweight="bold"
            )

        if churned[i] > 5:
            ax.text(
                i,
                retained[i] + churned[i] / 2,
                f"{churned[i]:.1f}%",
                ha="center",
                va="center",
                color="white",
                fontsize=9,
                fontweight="bold"
            )
        else:
            ax.text(
                i,
                102,
                f"{churned[i]:.1f}%",
                ha="center",
                va="bottom",
                color="#F28C45",
                fontsize=9,
                fontweight="bold"
            )

    # Tampilan sumbu
    ax.set_xticks(list(x))

    ax.set_xticklabels(
        tenure_churn.index,
        color="white",
        fontsize=9
    )

    ax.set_ylim(0, 110)

    ax.set_ylabel(
        "Persentase Pelanggan (%)",
        color="white"
    )

    ax.tick_params(
        axis="y",
        colors="#cbd5e1"
    )

    ax.grid(
        axis="y",
        color="#64748b",
        alpha=0.2,
        linestyle="--"
    )

    ax.set_axisbelow(True)

    # Hilangkan garis tepi atas dan kanan
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")

    # Legend
    legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=2,
        frameon=False
    )

    for text_item in legend.get_texts():
        text_item.set_color("white")

    plt.tight_layout()

    # Simpan grafik transparan
    buf = io.BytesIO()

    fig.savefig(
        buf,
        format="png",
        transparent=True,
        bbox_inches="tight",
        dpi=200
    )

    buf.seek(0)

    st.image(
        buf,
        use_container_width=True
    )

    plt.close(fig)

    st.caption(
        "Grafik menunjukkan persentase pelanggan bertahan "
        "dan berhenti berdasarkan kelompok lama berlangganan."
    )


    # =================================
    # 6. PREVIEW DATASET
    # =================================

    st.subheader("Pratinjau Data Pelanggan")

    st.caption(
        "Menampilkan 10 data pelanggan pertama dari dataset."
    )

    st.dataframe(
        df.head(10).rename(columns={
            "customerID": "ID Pelanggan",
            "gender": "Jenis Kelamin",
            "SeniorCitizen": "Lansia",
            "Partner": "Memiliki Pasangan",
            "Dependents": "Memiliki Tanggungan",
            "tenure": "Lama Berlangganan",
            "PhoneService": "Layanan Telepon",
            "MultipleLines": "Beberapa Saluran Telepon",
            "InternetService": "Layanan Internet",
            "OnlineSecurity": "Keamanan Online",
            "OnlineBackup": "Cadangan Online",
            "DeviceProtection": "Perlindungan Perangkat",
            "TechSupport": "Dukungan Teknis",
            "StreamingTV": "Streaming TV",
            "StreamingMovies": "Streaming Film",
            "Contract": "Jenis Kontrak",
            "PaperlessBilling": "Tagihan Digital",
            "PaymentMethod": "Metode Pembayaran",
            "MonthlyCharges": "Biaya Bulanan",
            "TotalCharges": "Total Biaya",
            "Churn": "Status Berhenti"
        }),
        use_container_width=True,
        hide_index=True,
        height=380
    )


# =====================================
# 7. CUSTOMER PREDICTION
# =====================================

elif page == "Customer Prediction":

    st.title("🎯 Prediksi Risiko Churn")

    st.caption(
        "Analisis kemungkinan pelanggan berhenti "
        "berlangganan berdasarkan informasi layanan."
    )

    X = df.drop(columns=["customerID", "Churn"])

    numeric_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    # Kelompok fitur
    feature_groups = {
        "👤 Informasi Pelanggan": [
            "gender",
            "SeniorCitizen",
            "Partner",
            "Dependents"
        ],

        "📡 Layanan yang Digunakan": [
            "PhoneService",
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies"
        ],

        "💳 Informasi Langganan": [
            "tenure",
            "Contract",
            "PaperlessBilling",
            "PaymentMethod",
            "MonthlyCharges",
            "TotalCharges"
        ]
    }

    with st.form("prediction_form"):

        st.subheader("Informasi Pelanggan")

        st.write(
            "Silakan lengkapi informasi berikut "
            "untuk mendapatkan hasil prediksi."
        )

        input_data = {}

        for group_name, features in feature_groups.items():

            st.divider()

            st.markdown(f"#### {group_name}")

            col1, col2 = st.columns(2)

            for i, feature in enumerate(features):

                if feature not in X.columns:
                    continue

                container = col1 if i % 2 == 0 else col2

                with container:

                    label = feature_labels.get(
                        feature,
                        feature
                    )

                    
                    if feature in numeric_features:

                        minimum = float(X[feature].min())
                        maximum = float(X[feature].max())
                        default = float(X[feature].median())

                        # Pelanggan Senior: tampilkan sebagai Ya/Tidak
                        if feature == "SeniorCitizen":

                            value = st.selectbox(
                                label,
                                options=[0, 1],
                                format_func=lambda x: "Ya" if x == 1 else "Tidak"
                            )

                        # Fitur angka bulat seperti tenure
                        elif pd.api.types.is_integer_dtype(X[feature]):

                            value = st.number_input(
                                label,
                                min_value=int(minimum),
                                max_value=int(maximum),
                                value=int(default),
                                step=1
                            )

                        # Fitur angka desimal seperti biaya
                        else:

                            value = st.number_input(
                                label,
                                min_value=minimum,
                                max_value=maximum,
                                value=default,
                                step=0.5,
                                format="%.2f"
                            )


                    else:

                        options = sorted(
                            X[feature].dropna().unique().tolist()
                        )

                        if feature == "Contract":

                            value = st.selectbox(
                                label,
                                options,
                                format_func=lambda x: contract_labels.get(x, x)
                            )

                        elif feature == "PaymentMethod":

                            value = st.selectbox(
                                label,
                                options,
                                format_func=lambda x: payment_labels.get(x, x)
                            )

                        else:

                            value = st.selectbox(
                                label,
                                options
                            )

                    input_data[feature] = value

        st.divider()

        submitted = st.form_submit_button(
            "🔍 Prediksi Risiko Berhenti Berlangganan",
            use_container_width=True
        )

    if submitted:


        input_df = pd.DataFrame(
            [input_data],
            columns=X.columns
        )

        # =====================================
        # VALIDASI KONSISTENSI TOTAL CHARGES
        # =====================================

        if all(
            col in input_df.columns
            for col in ["tenure", "MonthlyCharges", "TotalCharges"]
        ):

            tenure = float(input_df["tenure"].iloc[0])
            monthly_charges = float(input_df["MonthlyCharges"].iloc[0])
            total_charges = float(input_df["TotalCharges"].iloc[0])

            expected_total = tenure * monthly_charges

            if expected_total > 0:

                ratio = total_charges / expected_total

                if ratio > 2 or ratio < 0.5:

                    st.warning(
                        "Perhatian: Total Biaya terlihat kurang konsisten "
                        "dengan Lama Berlangganan dan Biaya Bulanan. "
                        "Silakan periksa kembali input Anda."
                    )

        prediction = model.predict(input_df)[0]

        probabilities = model.predict_proba(input_df)[0]

        churn_probability = probabilities[1] * 100
        retention_probability = probabilities[0] * 100

        
        # =====================================
        # HASIL PREDIKSI
        # =====================================

        st.divider()

        st.subheader("📊 Hasil Prediksi Pelanggan")

        st.caption(
            "Berikut hasil analisis model berdasarkan informasi "
            "pelanggan yang telah dimasukkan."
        )

        # Kartu probabilitas
        col1, col2 = st.columns(2)

        with col1:

            with st.container(border=True):

                st.markdown("#### 🔴 Risiko Churn")

                st.metric(
                    "Probabilitas Berhenti",
                    f"{churn_probability:.2f}%"
                )

                st.progress(float(probabilities[1]))

        with col2:

            with st.container(border=True):

                st.markdown("#### 🟢 Retensi Pelanggan")

                st.metric(
                    "Probabilitas Bertahan",
                    f"{retention_probability:.2f}%"
                )

                st.progress(float(probabilities[0]))

        # Status prediksi
        st.markdown("### Kesimpulan Model")

        if prediction == 1:

            st.error(
                "⚠️ RISIKO CHURN TINGGI\n\n"
                "Model memprediksi pelanggan berpotensi "
                "berhenti berlangganan."
            )

        else:

            st.success(
                "✅ PELANGGAN DIPREDIKSI BERTAHAN\n\n"
                "Model memprediksi pelanggan tidak berhenti "
                "berlangganan."
            )

        st.caption(
            "Catatan: probabilitas merupakan estimasi model, "
            "bukan kepastian perilaku pelanggan."
        )


        # =====================================
        # SHAP EXPLANATION
        # =====================================

        st.divider()

        # Header SHAP + tombol informasi
        shap_header, info_col = st.columns([10, 1])

        with shap_header:
            st.subheader("Explainable AI (SHAP)")

        with info_col:
            with st.popover("ⓘ"):
                st.markdown("### Cara Membaca Hasil SHAP")

                st.markdown("""
                **🔴 Nilai positif (+)**

                Mendorong prediksi ke arah Churn.

                **🔵 Nilai negatif (-)**

                Mendorong prediksi ke arah pelanggan bertahan.

                **📊 Nilai absolut lebih besar**

                Menunjukkan kontribusi yang lebih kuat terhadap output model.

                **⚠️ Perlu diingat**

                Nilai SHAP bukan persentase kemungkinan Churn.
                SHAP menjelaskan kontribusi fitur terhadap prediksi,
                bukan membuktikan penyebab pelanggan berhenti.
                """)

        st.write(
            "SHAP membantu menjelaskan faktor-faktor yang "
            "memengaruhi hasil prediksi pelanggan."
        )

        # Transformasi input
        transformed_input = preprocessor.transform(input_df)

        if hasattr(transformed_input, "toarray"):
            transformed_input = transformed_input.toarray()

        # Menghitung SHAP
        shap_result = explainer(transformed_input)
        
        feature_names = preprocessor.get_feature_names_out()

        # =====================================
        # MENGGABUNGKAN FITUR ONE-HOT ENCODING
        # =====================================

        column_labels = {
            "tenure": "Lama Berlangganan",
            "MonthlyCharges": "Biaya Bulanan",
            "TotalCharges": "Total Biaya",
            "gender": "Jenis Kelamin",
            "SeniorCitizen": "Pelanggan Senior",
            "Partner": "Status Pasangan",
            "Dependents": "Tanggungan",
            "PhoneService": "Layanan Telepon",
            "MultipleLines": "Saluran Telepon",
            "InternetService": "Jenis Internet",
            "OnlineSecurity": "Keamanan Online",
            "OnlineBackup": "Cadangan Online",
            "DeviceProtection": "Perlindungan Perangkat",
            "TechSupport": "Dukungan Teknis",
            "StreamingTV": "Layanan Streaming TV",
            "StreamingMovies": "Layanan Streaming Film",
            "Contract": "Jenis Kontrak",
            "PaperlessBilling": "Tagihan Elektronik",
            "PaymentMethod": "Metode Pembayaran"
        }

        # Nilai SHAP dari satu pelanggan
        shap_values = np.array(shap_result.values[0])

        # Menyimpan kontribusi berdasarkan fitur asli
        grouped_values = {}

        original_features = list(input_df.columns)

        for encoded_name, shap_value in zip(
            feature_names,
            shap_values
        ):

            encoded_name = str(encoded_name)

            original_name = None

            if encoded_name.startswith("num__"):

                original_name = encoded_name.replace(
                    "num__", "", 1
                )

            elif encoded_name.startswith("cat__"):

                encoded_name = encoded_name.replace(
                    "cat__", "", 1
                )

                # Cocokkan dengan nama kolom asli
                matched_features = [
                    feature
                    for feature in original_features
                    if encoded_name == feature
                    or encoded_name.startswith(feature + "_")
                ]

                if matched_features:

                    # Memilih nama kolom yang paling spesifik
                    original_name = max(
                        matched_features,
                        key=len
                    )

            if original_name is None:
                original_name = encoded_name

            if original_name not in grouped_values:
                grouped_values[original_name] = 0.0

            grouped_values[original_name] += float(shap_value)

        # =====================================
        # MEMBUAT SHAP EXPLANATION BARU
        # =====================================

        grouped_names = list(grouped_values.keys())

        grouped_shap_values = np.array([
            grouped_values[name]
            for name in grouped_names
        ])

        translated_names = [
            column_labels.get(name, name)
            for name in grouped_names
        ]

        # Nilai asli dari formulir pelanggan
        grouped_data = np.array([
            str(input_df.iloc[0][name])
            for name in grouped_names
        ], dtype=object)

        shap_explanation = shap.Explanation(
            values=grouped_shap_values,
            base_values=shap_result.base_values[0],
            data=grouped_data,
            feature_names=translated_names
        )


        # =====================================
        # 1. VISUALISASI WATERFALL
        # =====================================

        st.markdown("### Faktor yang Memengaruhi Prediksi")

        shap.plots.waterfall(
            shap_explanation,
            max_display=12,
            show=False
        )

        fig = plt.gcf()

        # Menyesuaikan tampilan grafik
        fig.patch.set_alpha(0)

        for axis in fig.axes:

            axis.set_facecolor("none")

            for text_item in axis.texts:
                text_item.set_color("#E5E7EB")

            axis.tick_params(
                axis="both",
                colors="#E5E7EB",
                labelsize=10
            )

            axis.xaxis.label.set_color("#E5E7EB")
            axis.yaxis.label.set_color("#E5E7EB")

            for spine in axis.spines.values():
                spine.set_color("#64748B")

        for text_item in fig.texts:
            text_item.set_color("#E5E7EB")
F
        # Menampilkan grafik
        buf = io.BytesIO()

        fig.savefig(
            buf,
            format="png",
            transparent=True,
            bbox_inches="tight",
            dpi=200
        )

        buf.seek(0)

        st.image(
            buf,
            use_container_width=True
        )

        plt.close(fig)
        buf.close()

        st.caption(
            "Merah menunjukkan faktor yang mendorong prediksi "
            "ke arah Churn, sedangkan biru menunjukkan faktor "
            "yang mendorong prediksi ke arah pelanggan bertahan."
        )

        # =====================================
        # 2. INTERPRETASI HASIL SHAP
        # =====================================

        st.divider()

        st.subheader("Memahami Alasan Prediksi AI")

        st.write(
            "Berikut adalah faktor yang paling berpengaruh "
            "terhadap hasil prediksi untuk pelanggan yang sedang dianalisis."
        )

        values = np.array(shap_explanation.values).flatten()
        names = list(shap_explanation.feature_names)

        # Memisahkan kontribusi positif dan negatif
        positive_idx = np.where(values > 0)[0]
        negative_idx = np.where(values < 0)[0]

        positive_idx = sorted(
            positive_idx,
            key=lambda i: values[i],
            reverse=True
        )[:3]

        negative_idx = sorted(
            negative_idx,
            key=lambda i: values[i]
        )[:3]

        col1, col2 = st.columns(2)

        # Faktor yang mendorong Churn
        with col1:

            st.markdown("### 🔴 Meningkatkan Risiko Churn")

            if len(positive_idx) == 0:

                st.success(
                    "Tidak ada faktor yang mendorong prediksi ke arah Churn."
                )

            else:

                for i in positive_idx:

                    st.markdown(
                        f"**{names[i]} ({values[i]:+.3f})**"
                    )

                    st.write(
                        "Kontribusi faktor ini membuat model "
                        "lebih condong memprediksi pelanggan berhenti."
                    )

        # Faktor yang mendorong pelanggan bertahan
        with col2:

            st.markdown("### 🔵 Menurunkan Risiko Churn")

            if len(negative_idx) == 0:

                st.info(
                    "Tidak ada faktor yang mendorong prediksi ke arah No Churn."
                )

            else:

                for i in negative_idx:

                    st.markdown(
                        f"**{names[i]} ({values[i]:.3f})**"
                    )

                    st.write(
                        "Kontribusi faktor ini membuat model "
                        "lebih condong memprediksi pelanggan bertahan."
                    )

        # =====================================
        # 4. RINGKASAN HASIL ANALISIS
        # =====================================

        st.divider()

        st.subheader("Ringkasan Hasil Analisis")

        st.write(
            "Berikut kesimpulan sederhana berdasarkan faktor "
            "yang memengaruhi prediksi pelanggan."
        )

        # Mengurutkan faktor berdasarkan kontribusi terbesar
        top_positive = sorted(
            positive_idx,
            key=lambda i: values[i],
            reverse=True
        )

        top_negative = sorted(
            negative_idx,
            key=lambda i: values[i]
        )

        summary_parts = []

        if len(top_positive) > 0:

            positive_name = names[top_positive[0]]

            summary_parts.append(
                f"**{positive_name}** memberikan kontribusi "
                "ke arah peningkatan risiko Churn."
            )

        if len(top_negative) > 0:

            negative_name = names[top_negative[0]]

            summary_parts.append(
                f"**{negative_name}** memberikan kontribusi "
                "ke arah penurunan risiko Churn."
            )

        if prediction == 1:

            conclusion = (
                "Berdasarkan keseluruhan informasi pelanggan, "
                "model memprediksi pelanggan berpotensi berhenti "
                "berlangganan."
            )

        else:

            conclusion = (
                "Berdasarkan keseluruhan informasi pelanggan, "
                "model memprediksi pelanggan cenderung tetap "
                "berlangganan."
            )

        for sentence in summary_parts:
            st.markdown(f"- {sentence}")

        st.info(conclusion)

        st.caption(
            "Ringkasan ini merupakan penjelasan kontribusi fitur "
            "terhadap prediksi model, bukan bukti hubungan sebab-akibat."
        )

# =====================================
# 8. MODEL PERFORMANCE
# =====================================

elif page == "Model Performance":

    st.title("📈 Evaluasi Performa Model")

    st.caption(
        "Evaluasi kemampuan model dalam memprediksi "
        "pelanggan yang berhenti berlangganan."
    )

    # =================================
    # 8.1 PERSIAPAN DATA TESTING
    # =================================

    X = df.drop(columns=["customerID", "Churn"])

    y = df["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Prediksi menggunakan model Logistic Regression
    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    # =================================
    # 8.2 MENGHITUNG METRIK EVALUASI
    # =================================

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)

    st.subheader("Ringkasan Performa Model")

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Accuracy", f"{accuracy:.2%}")
    col2.metric("Precision", f"{precision:.2%}")
    col3.metric("Recall", f"{recall:.2%}")
    col4.metric("F1 Score", f"{f1:.2%}")
    col5.metric("ROC-AUC", f"{auc:.2%}")

    st.caption(
        "Metrik dihitung berdasarkan data testing sebesar 20%."
    )

    st.divider()


    # =====================================
    # 8.3 PERBANDINGAN PERFORMA MODEL
    # =====================================

    st.subheader("Perbandingan Performa Algoritma")

    comparison_data = pd.DataFrame({
        "Metrik": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ],
        "Logistic Regression": [
            0.7381, 0.5043, 0.7834, 0.6136, 0.8416
        ],
        "Random Forest": [
            0.7700, 0.5590, 0.6337, 0.5940, 0.8225
        ]
    })

    st.dataframe(
        comparison_data.style.format({
            "Logistic Regression": "{:.2%}",
            "Random Forest": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        """
        **Kesimpulan Perbandingan**

        Logistic Regression memiliki Recall dan ROC-AUC
        lebih tinggi dibandingkan Random Forest.

        Random Forest memiliki Accuracy dan Precision
        lebih tinggi.

        Logistic Regression dipilih sebagai model utama
        karena memiliki kemampuan deteksi Churn yang lebih baik
        berdasarkan nilai Recall.
        """
    )

    st.divider()

    # =================================
    # 8.3 CONFUSION MATRIX
    # =================================

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    col1, col2 = st.columns([1.1, 1])

    with col1:

        fig, ax = plt.subplots(figsize=(6, 5))

        fig.patch.set_alpha(0)
        ax.set_facecolor("none")

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Bertahan", "Churn"],
            yticklabels=["Bertahan", "Churn"],
            linewidths=1,
            linecolor="#0B1220",
            cbar=False,
            annot_kws={"size": 14, "weight": "bold"},
            ax=ax
        )

        ax.set_xlabel(
            "Hasil Prediksi",
            color="white"
        )

        ax.set_ylabel(
            "Kondisi Aktual",
            color="white"
        )

        ax.tick_params(colors="white")

        st.pyplot(fig)
        plt.close(fig)

    with col2:

        tn, fp, fn, tp = cm.ravel()

        st.markdown("#### Rincian Hasil Prediksi")

        st.success(
            f"**True Negative: {tn:,}**\n\n"
            "Pelanggan bertahan dan berhasil diprediksi bertahan."
        )

        st.error(
            f"**False Positive: {fp:,}**\n\n"
            "Pelanggan bertahan tetapi diprediksi Churn."
        )

        st.warning(
            f"**False Negative: {fn:,}**\n\n"
            "Pelanggan Churn tetapi diprediksi bertahan."
        )

        st.info(
            f"**True Positive: {tp:,}**\n\n"
            "Pelanggan Churn dan berhasil diprediksi Churn."
        )

    st.divider()

    # =================================
    # 8.4 ROC CURVE
    # =================================

    st.subheader("ROC Curve")

    fpr, tpr, thresholds = roc_curve(
        y_test,
        y_prob
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    ax.plot(
        fpr,
        tpr,
        label=f"Logistic Regression (AUC = {auc:.2%})",
        linewidth=2.5,
        color="#2997E5"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="#94A3B8",
        label="Baseline"
    )

    ax.set_xlabel(
        "False Positive Rate",
        color="white"
    )

    ax.set_ylabel(
        "True Positive Rate",
        color="white"
    )

    ax.set_title(
        "Receiver Operating Characteristic",
        color="white"
    )

    ax.tick_params(colors="white")

    ax.legend(
        facecolor="#172338",
        labelcolor="white"
    )

    ax.grid(
        alpha=0.15,
        color="white"
    )

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Semakin dekat kurva ke sudut kiri atas, "
        "semakin baik kemampuan model membedakan kelas."
    )

    st.divider()

    # =================================
    # 8.5 KESIMPULAN EVALUASI
    # =================================

    st.subheader("Kesimpulan Evaluasi Model")

    st.markdown(
        f"""
        Model yang dievaluasi: **Logistic Regression**

        - Accuracy: **{accuracy:.2%}**
        - Precision: **{precision:.2%}**
        - Recall: **{recall:.2%}**
        - F1 Score: **{f1:.2%}**
        - ROC-AUC: **{auc:.2%}**
        """
    )

    st.info(
        f"""
        Model berhasil mendeteksi sekitar **{recall:.2%}**
        dari seluruh pelanggan yang benar-benar berhenti
        berlangganan pada data testing.

        Nilai ROC-AUC sebesar **{auc:.2%}** menunjukkan
        kemampuan model dalam membedakan pelanggan yang
        bertahan dan pelanggan yang berhenti.
        """
    )

    st.caption(
        "Hasil evaluasi merupakan performa model pada data testing, "
        "bukan jaminan hasil prediksi untuk setiap pelanggan."
    )

# =====================================
# 9. FOOTER
# =====================================

st.divider()

st.caption(
    "Customer Churn Prediction | Machine Learning Portfolio Project"
)