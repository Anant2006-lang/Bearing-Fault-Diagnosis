import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os

import plotly.graph_objects as go
from scipy.stats import skew, kurtosis
from scipy.fft import rfft, rfftfreq


# ---------------- CONFIGURATION ----------------

MODEL_PATH = "transfer_rf_cwru.pkl"

FS = 48000
WINDOW_SIZE = 2048
SCALE_FACTOR = 10.0

FEATURE_NAMES = [
    "skewness",
    "kurtosis",
    "crest_factor",
    "form_factor",
    "abs_max_norm",
    "iqr_norm",
    "order_0_2",
    "order_2_5",
    "order_5_10",
    "order_10_25",
    "order_25_60",
    "spectral_centroid_order",
    "spectral_entropy",
]

LABELS = {
    0: "Healthy",
    1: "Inner Race",
    2: "Outer Race",
}

# ---------------- UI THEME ----------------

ACCENT = "#00D1C1"
BG = "#0B1220"
PANEL = "#121B2E"
BORDER = "#22314D"
TEXT = "#E6EDF7"
MUTED = "#8FA3C2"

CLASS_STYLE = {
    "Healthy": {
        "color": "#22C55E",
        "icon": "✅",
        "headline": "Bearing is healthy",
        "advice": "No fault signature detected. Continue normal operation and "
                  "keep routine monitoring on schedule.",
    },
    "Inner Race": {
        "color": "#F59E0B",
        "icon": "⚠️",
        "headline": "Inner race fault detected",
        "advice": "Inner race fault detected. Schedule an inspection soon and "
                  "increase monitoring frequency until the bearing is checked.",
    },
    "Outer Race": {
        "color": "#EF4444",
        "icon": "🚨",
        "headline": "Outer race fault detected",
        "advice": "Outer race fault detected. Plan a prompt inspection and "
                  "replacement; avoid running at high load until resolved.",
    },
}

UNKNOWN_STYLE = {
    "color": ACCENT,
    "icon": "ℹ️",
    "headline": "Condition identified",
    "advice": "The model returned a class that is not in the label map. "
              "Check the model classes shown in the sidebar.",
}

ORDER_BANDS = [
    (0.5, 2.5),
    (2.5, 5.5),
    (5.5, 10.5),
    (10.5, 25.0),
    (25.0, 60.0),
]

TIME_FEATURES = FEATURE_NAMES[:6]
BAND_FEATURES = FEATURE_NAMES[6:11]


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Bearing Fault Diagnosis",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------- STREAMLIT VERSION COMPAT ----------------

def _version_tuple():
    try:
        return tuple(int(p) for p in st.__version__.split(".")[:2])
    except Exception:
        return (0, 0)


# Newer Streamlit replaced use_container_width=True with width="stretch".
STRETCH = (
    {"width": "stretch"}
    if _version_tuple() >= (1, 50)
    else {"use_container_width": True}
)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None

    return joblib.load(MODEL_PATH)


model = load_model()


# ---------------- FEATURE EXTRACTION ----------------

def extract_features(signal, shaft_hz):

    signal = np.asarray(signal, dtype=np.float64)
    signal = signal * SCALE_FACTOR

    raw_rms = np.sqrt(np.mean(signal ** 2))
    raw_mean = np.mean(signal)

    if raw_rms == 0:
        raw_rms = 1e-12

    abs_signal = np.abs(signal)

    crest_factor = np.max(abs_signal) / raw_rms

    mean_abs = np.mean(abs_signal)
    if mean_abs == 0:
        mean_abs = 1e-12

    form_factor = raw_rms / mean_abs

    std_val = np.std(signal)

    if std_val < 1e-12:
        normalized_signal = np.zeros_like(signal)
    else:
        normalized_signal = (
            signal - raw_mean
        ) / std_val

    # Time-domain features
    skewness_value = skew(normalized_signal)
    kurtosis_value = kurtosis(normalized_signal)

    abs_max_norm = np.max(
        np.abs(normalized_signal)
    )

    q75, q25 = np.percentile(
        normalized_signal, [75, 25]
    )

    iqr_norm = q75 - q25

    # Frequency-domain features
    fft_values = np.abs(
        rfft(normalized_signal)
    ) / WINDOW_SIZE

    frequencies = rfftfreq(
        WINDOW_SIZE, d=1.0 / FS
    )

    orders = frequencies / shaft_hz

    spectral_energy = fft_values ** 2

    total_energy = np.sum(spectral_energy)

    if total_energy < 1e-12:
        total_energy = 1e-12

    # Shaft-order energy ratios
    order_bands = [
        (0.5, 2.5),
        (2.5, 5.5),
        (5.5, 10.5),
        (10.5, 25.0),
        (25.0, 60.0),
    ]

    order_features = []

    for lower, upper in order_bands:

        mask = (
            (orders >= lower) &
            (orders < upper)
        )

        band_energy = np.sum(
            spectral_energy[mask]
        )

        order_features.append(
            band_energy / total_energy
        )

    # Spectral centroid in shaft orders
    spectral_centroid_order = (
        np.sum(orders * spectral_energy)
        / total_energy
    )

    # Spectral entropy
    probabilities = (
        spectral_energy / total_energy
    )

    probabilities = probabilities[
        probabilities > 0
    ]

    spectral_entropy = -np.sum(
        probabilities * np.log(probabilities)
    )

    features = [
        skewness_value,
        kurtosis_value,
        crest_factor,
        form_factor,
        abs_max_norm,
        iqr_norm,
        *order_features,
        spectral_centroid_order,
        spectral_entropy,
    ]

    return features


# ---------------- SIGNAL PROCESSING ----------------

def process_signal(signal, shaft_hz):

    signal = np.asarray(signal).squeeze()

    if signal.ndim != 1:
        raise ValueError(
            "Signal must be a one-dimensional vibration signal."
        )

    if shaft_hz <= 0:
        raise ValueError(
            "Shaft frequency must be greater than zero."
        )

    all_features = []

    for start in range(
        0,
        len(signal) - WINDOW_SIZE + 1,
        WINDOW_SIZE
    ):

        window = signal[
            start : start + WINDOW_SIZE
        ]

        features = extract_features(
            window,
            shaft_hz
        )

        all_features.append(features)

    if len(all_features) == 0:
        raise ValueError(
            f"Signal must contain at least {WINDOW_SIZE} samples."
        )

    return np.array(all_features)


# ---------------- UI HELPERS: STYLING ----------------

def inject_css():
    """Inject the custom dark industrial theme."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"], .stApp {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background:
                radial-gradient(1200px 500px at 85% -10%, rgba(0,209,193,0.10), transparent 60%),
                radial-gradient(900px 400px at -10% 0%, rgba(56,98,214,0.10), transparent 55%),
                #0B1220;
        }

        /* Clean chrome: hide menu, footer and the Deploy button */
        #MainMenu, footer, .stDeployButton,
        [data-testid="stDeployButton"],
        [data-testid="stToolbar"] { display: none !important; visibility: hidden !important; }
        header[data-testid="stHeader"] { background: transparent; }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1250px;
        }

        /* Hero */
        .hero {
            padding: 2rem 2.2rem;
            border-radius: 20px;
            border: 1px solid #22314D;
            background: linear-gradient(120deg, #101A30 0%, #0F2A3F 55%, #0B3B45 100%);
            box-shadow: 0 10px 40px rgba(0,0,0,0.35);
            margin-bottom: 1.4rem;
        }
        .hero h1 {
            margin: 0;
            font-size: 2.3rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #F2F7FF;
        }
        .hero p {
            margin: 0.5rem 0 1rem 0;
            color: #A9BCD8;
            font-size: 1.02rem;
            max-width: 720px;
            line-height: 1.55;
        }
        .badge {
            display: inline-block;
            padding: 0.28rem 0.75rem;
            margin: 0 0.4rem 0.4rem 0;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            color: #00D1C1;
            background: rgba(0,209,193,0.10);
            border: 1px solid rgba(0,209,193,0.35);
        }

        /* Cards */
        .card {
            padding: 1.2rem 1.4rem;
            border-radius: 16px;
            border: 1px solid #22314D;
            background: #121B2E;
            box-shadow: 0 6px 24px rgba(0,0,0,0.25);
            margin-bottom: 1rem;
        }
        .card h4 { margin: 0 0 0.4rem 0; color: #E6EDF7; font-weight: 700; }
        .card p, .card li { color: #A9BCD8; line-height: 1.6; font-size: 0.95rem; }

        .empty-state {
            text-align: center;
            padding: 2.6rem 1.5rem;
            border-radius: 16px;
            border: 1.5px dashed #2D4266;
            background: rgba(18,27,46,0.6);
            margin: 0.8rem 0 1rem 0;
        }
        .empty-state .big { font-size: 2.8rem; }
        .empty-state h3 { margin: 0.4rem 0 0.3rem 0; color: #E6EDF7; }
        .empty-state p { color: #8FA3C2; margin: 0; }

        /* Result card */
        .result-card {
            padding: 1.6rem 1.8rem;
            border-radius: 18px;
            border: 1px solid var(--c);
            background: linear-gradient(135deg, color-mix(in srgb, var(--c) 18%, #0B1220) 0%, #121B2E 70%);
            box-shadow: 0 10px 36px rgba(0,0,0,0.35);
            margin: 0.6rem 0 1rem 0;
        }
        .result-card .tag { color: #A9BCD8; font-size: 0.85rem; font-weight: 600; }
        .result-card .title {
            display: flex; align-items: center; gap: 0.7rem;
            font-size: 2rem; font-weight: 800; color: var(--c);
            margin: 0.2rem 0 0.5rem 0;
        }
        .result-card .advice { color: #D4DFF0; font-size: 1rem; line-height: 1.55; margin: 0; }

        /* Metrics */
        [data-testid="stMetric"] {
            background: #121B2E;
            border: 1px solid #22314D;
            border-radius: 14px;
            padding: 0.9rem 1rem;
        }
        [data-testid="stMetricLabel"] { color: #8FA3C2; }
        [data-testid="stMetricValue"] { color: #E6EDF7; font-weight: 700; }

        /* Buttons */
        .stButton > button, .stDownloadButton > button {
            border-radius: 12px;
            border: 1px solid #2D4266;
            background: #15203A;
            color: #E6EDF7;
            font-weight: 600;
            padding: 0.55rem 1.2rem;
            transition: all 0.18s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: #00D1C1;
            color: #00D1C1;
            transform: translateY(-1px);
            box-shadow: 0 6px 18px rgba(0,209,193,0.18);
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #00D1C1, #0EA5E9);
            color: #04121F;
            border: none;
            font-weight: 700;
            font-size: 1.02rem;
            padding: 0.7rem 1.4rem;
        }
        .stButton > button[kind="primary"]:hover {
            color: #04121F;
            box-shadow: 0 8px 26px rgba(0,209,193,0.38);
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] { gap: 0.4rem; border-bottom: 1px solid #22314D; }
        .stTabs [data-baseweb="tab"] {
            height: 2.8rem;
            padding: 0 1.1rem;
            border-radius: 10px 10px 0 0;
            color: #8FA3C2;
            font-weight: 600;
        }
        .stTabs [aria-selected="true"] { color: #00D1C1; }

        /* File uploader */
        [data-testid="stFileUploader"] section {
            background: #0F1830;
            border: 1.5px dashed #2D4266;
            border-radius: 14px;
        }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background: #0E1627;
            border-right: 1px solid #22314D;
        }
        .side-title { font-weight: 700; color: #E6EDF7; margin-bottom: 0.4rem; }
        .kv { display: flex; justify-content: space-between; padding: 0.28rem 0;
              border-bottom: 1px solid #1B2A45; font-size: 0.88rem; }
        .kv span:first-child { color: #8FA3C2; }
        .kv span:last-child { color: #E6EDF7; font-weight: 600; }
        .status-ok { color: #22C55E !important; }
        .status-bad { color: #EF4444 !important; }

        .stDataFrame { border-radius: 12px; overflow: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header():
    """Hero banner with project badges."""
    st.markdown(
        f"""
        <div class="hero">
            <h1>⚙️ Bearing Fault Diagnosis</h1>
            <p>Upload a vibration signal and get an instant bearing condition
            diagnosis from a Random Forest model trained on the CWRU dataset.</p>
            <span class="badge">Random Forest</span>
            <span class="badge">CWRU Dataset</span>
            <span class="badge">{len(FEATURE_NAMES)} Features</span>
            <span class="badge">{FS // 1000} kHz</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def empty_state(icon, title, text):
    """Friendly placeholder shown when there is nothing to display yet."""
    st.markdown(
        f"""
        <div class="empty-state">
            <div class="big">{icon}</div>
            <h3>{title}</h3>
            <p>{text}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig, height=360):
    """Apply a consistent dark theme to Plotly figures."""
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=TEXT),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="#1B2A45", zeroline=False)
    fig.update_yaxes(gridcolor="#1B2A45", zeroline=False)
    return fig


# ---------------- SESSION STATE ----------------

def init_state():
    defaults = {
        "raw_signal": None,
        "signal_source": None,
        "last_upload_id": None,
        "result": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ---------------- SIGNAL LOADING / VALIDATION ----------------

def load_npy(uploaded_file):
    """Read and validate an uploaded .npy file. Returns an array or raises ValueError."""
    if not uploaded_file.name.lower().endswith(".npy"):
        raise ValueError("Wrong file type. Please upload a .npy file.")

    try:
        data = np.load(uploaded_file, allow_pickle=False)
    except Exception:
        raise ValueError(
            "This file could not be read as a NumPy array. "
            "Re-save it with np.save() and upload again."
        )

    data = np.asarray(data)

    if not np.issubdtype(data.dtype, np.number):
        raise ValueError("The array must contain numeric values.")

    # Accept (2, N) by transposing to (N, 2)
    if data.ndim == 2 and data.shape[0] <= 2 < data.shape[1]:
        data = data.T

    if data.ndim == 2 and data.shape[1] == 1:
        data = data[:, 0]

    if data.ndim not in (1, 2):
        raise ValueError(
            f"Unsupported shape {data.shape}. Use (N,) or (N, 2)."
        )

    if not np.all(np.isfinite(data)):
        raise ValueError("The signal contains NaN or infinite values.")

    if data.shape[0] < WINDOW_SIZE:
        raise ValueError(
            f"Signal is too short: {data.shape[0]:,} samples. "
            f"At least {WINDOW_SIZE:,} samples are required."
        )

    return data


def make_demo_signal(shaft_hz, seconds=5.0):
    """Synthetic sinusoid + harmonics + noise, for trying the app without a file."""
    rng = np.random.default_rng(42)
    t = np.arange(int(FS * seconds)) / FS
    sig = (
        0.05 * np.sin(2 * np.pi * shaft_hz * t)
        + 0.02 * np.sin(2 * np.pi * 3.5 * shaft_hz * t)
        + 0.01 * np.sin(2 * np.pi * 7.0 * shaft_hz * t)
        + 0.02 * rng.standard_normal(t.size)
    )
    return sig


def get_active_signal(channel):
    """Return the 1-D signal selected from session state, or None."""
    raw = st.session_state.raw_signal
    if raw is None:
        return None
    if raw.ndim == 2:
        col = channel if channel < raw.shape[1] else 0
        return raw[:, col].astype(np.float64)
    return raw.astype(np.float64)


# ---------------- PREDICTION HELPERS ----------------

def to_label(value):
    """Map a raw model output (int or string) to a readable class name."""
    if isinstance(value, (int, np.integer)):
        return LABELS.get(int(value), str(value))

    text = str(value).strip()

    if text.lstrip("-").isdigit():
        return LABELS.get(int(text), text)

    lowered = text.lower()
    if "inner" in lowered:
        return "Inner Race"
    if "outer" in lowered:
        return "Outer Race"
    if "health" in lowered or "normal" in lowered:
        return "Healthy"

    return text


def class_style(label):
    return CLASS_STYLE.get(label, UNKNOWN_STYLE)


def run_diagnosis(signal, shaft_hz):
    """Run the full pipeline (windowing -> features -> prediction) with progress."""
    progress = st.progress(0, text="Validating signal...")

    progress.progress(15, text="Extracting features from windows...")
    feature_array = process_signal(signal, shaft_hz)

    feature_df = pd.DataFrame(feature_array, columns=FEATURE_NAMES)

    progress.progress(65, text="Running Random Forest model...")
    predictions = model.predict(feature_df)

    progress.progress(90, text="Summarizing results...")
    labels = [to_label(p) for p in predictions]
    counts = pd.Series(labels).value_counts()
    final_label = counts.idxmax()
    confidence = float(counts.max()) / len(labels)

    progress.progress(100, text="Done")
    progress.empty()

    return {
        "feature_df": feature_df,
        "labels": labels,
        "counts": counts,
        "final_label": final_label,
        "confidence": confidence,
    }


# ---------------- SIDEBAR ----------------

def render_sidebar():
    """Settings panel. Returns (shaft_hz, channel)."""
    with st.sidebar:
        st.markdown("### ⚙️ Settings")

        shaft_hz = st.number_input(
            "Shaft frequency (Hz)",
            min_value=1.0,
            max_value=100.0,
            value=29.53,
            step=0.5,
            help="Rotation speed of the shaft in Hz (RPM / 60).",
        )

        channel = st.selectbox(
            "Signal channel",
            options=[0, 1],
            format_func=lambda x: f"Channel {x + 1}",
            help="Used only when the uploaded file has two channels (N, 2).",
        )

        st.markdown("---")

        # Model info card
        loaded = model is not None
        status = (
            '<span class="status-ok">Loaded</span>'
            if loaded
            else '<span class="status-bad">Not found</span>'
        )

        classes_text = "-"
        if loaded and hasattr(model, "classes_"):
            classes_text = ", ".join(str(c) for c in model.classes_)

        st.markdown(
            f"""
            <div class="card">
                <div class="side-title">Model info</div>
                <div class="kv"><span>Status</span><span>{status}</span></div>
                <div class="kv"><span>Window size</span><span>{WINDOW_SIZE:,} samples</span></div>
                <div class="kv"><span>Sampling rate</span><span>{FS:,} Hz</span></div>
                <div class="kv"><span>Features</span><span>{len(FEATURE_NAMES)}</span></div>
                <div class="kv"><span>Model classes</span><span>{classes_text}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("How it works"):
            st.markdown(
                f"""
                1. **Upload** a vibration signal (.npy).
                2. The signal is split into **{WINDOW_SIZE}-sample windows**.
                3. **{len(FEATURE_NAMES)} features** are extracted from each window.
                4. The Random Forest predicts each window, and the
                   **majority vote** gives the final condition.
                """
            )

        with st.expander("Accepted file format"):
            st.markdown(
                f"""
                - NumPy `.npy` file, numeric values only
                - Shape `(N,)` for one channel or `(N, 2)` for two channels
                - At least **{WINDOW_SIZE:,} samples**, sampled at **{FS:,} Hz**
                """
            )
            st.code("np.save('signal.npy', signal)", language="python")

    return shaft_hz, channel


# ---------------- TAB 1: DIAGNOSE ----------------

def render_result(result, params_changed):
    """Result card, confidence gauge, distribution chart and report download."""
    label = result["final_label"]
    style = class_style(label)
    confidence = result["confidence"]
    n_windows = len(result["labels"])

    if params_changed:
        st.warning(
            "The signal, channel or shaft frequency changed since this result "
            "was computed. Run the diagnosis again to update it."
        )

    st.markdown(
        f"""
        <div class="result-card" style="--c: {style['color']};">
            <div class="tag">Predicted condition</div>
            <div class="title"><span>{style['icon']}</span><span>{label}</span></div>
            <p class="advice"><b>{style['headline']}.</b> {style['advice']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns([1, 1])

    with col_a:
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=confidence * 100,
                number={"suffix": "%", "font": {"size": 44}},
                title={"text": "Confidence (windows agreeing)"},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": MUTED},
                    "bar": {"color": style["color"]},
                    "bgcolor": "#0F1830",
                    "borderwidth": 0,
                },
            )
        )
        st.plotly_chart(style_fig(gauge, 300), **STRETCH)

    with col_b:
        counts = result["counts"]
        colors = [class_style(name)["color"] for name in counts.index]
        donut = go.Figure(
            go.Pie(
                labels=list(counts.index),
                values=list(counts.values),
                hole=0.62,
                marker=dict(colors=colors, line=dict(color=BG, width=2)),
                textinfo="percent",
            )
        )
        donut.update_layout(title="Per-window predictions")
        st.plotly_chart(style_fig(donut, 300), **STRETCH)

    m1, m2, m3 = st.columns(3)
    m1.metric("Windows analyzed", f"{n_windows:,}")
    m2.metric("Windows for winning class", f"{int(counts.max()):,}")
    m3.metric("Confidence", f"{confidence * 100:.1f}%")

    # Per-window report
    report = pd.DataFrame(
        {
            "window": np.arange(1, n_windows + 1),
            "start_sample": np.arange(n_windows) * WINDOW_SIZE,
            "start_time_s": np.round(np.arange(n_windows) * WINDOW_SIZE / FS, 4),
            "prediction": result["labels"],
        }
    )

    st.download_button(
        "Download report (CSV)",
        data=report.to_csv(index=False).encode("utf-8"),
        file_name="bearing_diagnosis_report.csv",
        mime="text/csv",
        **STRETCH,
    )


def render_diagnose_tab(shaft_hz, channel):
    """Upload, signal summary and run-diagnosis button."""
    st.markdown("#### Upload vibration signal")

    uploaded_file = st.file_uploader(
        "Upload vibration signal (.npy)",
        type=["npy"],
        label_visibility="collapsed",
    )

    # Load a newly uploaded file once (keyed by name + size)
    if uploaded_file is not None:
        upload_id = f"{uploaded_file.name}-{uploaded_file.size}"
        if upload_id != st.session_state.last_upload_id:
            try:
                data = load_npy(uploaded_file)
                st.session_state.raw_signal = data
                st.session_state.signal_source = uploaded_file.name
                st.session_state.last_upload_id = upload_id
                st.session_state.result = None
                st.toast("Signal uploaded successfully.", icon="✅")
            except ValueError as err:
                st.session_state.last_upload_id = upload_id
                st.error(str(err))
            except Exception as err:
                st.session_state.last_upload_id = upload_id
                st.error(f"Error processing file: {err}")

    col_demo, col_clear, _ = st.columns([1, 1, 3])

    with col_demo:
        if st.button("Load demo signal", **STRETCH):
            st.session_state.raw_signal = make_demo_signal(shaft_hz)
            st.session_state.signal_source = "Demo signal (synthetic)"
            st.session_state.result = None
            st.toast("Demo signal loaded.", icon="🧪")

    with col_clear:
        if st.button("Clear signal", **STRETCH):
            st.session_state.raw_signal = None
            st.session_state.signal_source = None
            st.session_state.result = None
            st.rerun()

    signal = get_active_signal(channel)

    if signal is None:
        empty_state(
            "📡",
            "No signal loaded yet",
            "Upload a .npy vibration file above, or click "
            "<b>Load demo signal</b> to try the app.",
        )
        return

    if st.session_state.signal_source and "Demo" in st.session_state.signal_source:
        st.info(
            "This is a synthetic demo signal. The prediction shows how the app "
            "works and is not a real bearing diagnosis."
        )

    # Signal summary
    st.markdown(f"#### Signal summary &nbsp;<span style='color:{MUTED};font-size:0.9rem;font-weight:500'>"
                f"{st.session_state.signal_source}</span>", unsafe_allow_html=True)

    rms = float(np.sqrt(np.mean(signal ** 2)))
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Samples", f"{len(signal):,}")
    c2.metric("Duration", f"{len(signal) / FS:.2f} s")
    c3.metric("Mean", f"{np.mean(signal):.4f}")
    c4.metric("RMS", f"{rms:.4f}")
    c5.metric("Peak", f"{np.max(np.abs(signal)):.4f}")

    st.markdown("&nbsp;", unsafe_allow_html=True)

    if st.button("Run Diagnosis", type="primary", **STRETCH):
        try:
            result = run_diagnosis(signal, shaft_hz)
            result["params"] = (
                st.session_state.signal_source,
                channel,
                float(shaft_hz),
                len(signal),
            )
            st.session_state.result = result
            st.toast("Diagnosis complete.", icon="🎯")
        except Exception as err:
            st.session_state.result = None
            st.error(f"Error processing signal: {err}")

    result = st.session_state.result
    if result is not None:
        current_params = (
            st.session_state.signal_source,
            channel,
            float(shaft_hz),
            len(signal),
        )
        st.markdown("#### Prediction result")
        render_result(result, result["params"] != current_params)


# ---------------- TAB 2: SIGNAL ANALYSIS ----------------

def render_analysis_tab(shaft_hz, channel):
    """Time-domain waveform and order spectrum."""
    signal = get_active_signal(channel)

    if signal is None:
        empty_state(
            "📈",
            "Nothing to analyze yet",
            "Load a signal in the Diagnose tab to see its waveform and spectrum.",
        )
        return

    # Time-domain: first two windows
    n_show = min(len(signal), 2 * WINDOW_SIZE)
    t = np.arange(n_show) / FS

    wave = go.Figure()
    wave.add_trace(
        go.Scatter(
            x=t,
            y=signal[:n_show],
            mode="lines",
            line=dict(color=ACCENT, width=1.2),
            name="Amplitude",
        )
    )
    if n_show > WINDOW_SIZE:
        wave.add_vline(
            x=WINDOW_SIZE / FS,
            line=dict(color=MUTED, dash="dot"),
            annotation_text="window boundary",
            annotation_font_color=MUTED,
        )
    wave.update_layout(
        title="Time-domain waveform (first two windows)",
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
    )
    st.plotly_chart(style_fig(wave, 340), **STRETCH)

    # Frequency-domain: average spectrum over up to 30 windows
    n_windows = min(len(signal) // WINDOW_SIZE, 30)
    spectra = []
    for i in range(n_windows):
        seg = signal[i * WINDOW_SIZE:(i + 1) * WINDOW_SIZE]
        seg = seg - np.mean(seg)
        spectra.append(np.abs(rfft(seg)) / WINDOW_SIZE)

    mean_spectrum = np.mean(spectra, axis=0)
    orders = rfftfreq(WINDOW_SIZE, d=1.0 / FS) / shaft_hz
    mask = orders <= 60

    spec = go.Figure()
    band_colors = ["#38BDF8", "#818CF8", "#A78BFA", "#F472B6", "#FB923C"]
    for (lo, hi), col in zip(ORDER_BANDS, band_colors):
        spec.add_vrect(
            x0=lo, x1=hi, fillcolor=col, opacity=0.07, line_width=0,
        )
    spec.add_trace(
        go.Scatter(
            x=orders[mask],
            y=mean_spectrum[mask],
            mode="lines",
            line=dict(color=ACCENT, width=1.4),
            fill="tozeroy",
            fillcolor="rgba(0,209,193,0.12)",
            name="Amplitude",
        )
    )
    spec.update_layout(
        title=f"Order spectrum (average of {n_windows} windows, shaded = feature bands)",
        xaxis_title="Shaft order (multiples of shaft frequency)",
        yaxis_title="Amplitude",
    )
    st.plotly_chart(style_fig(spec, 360), **STRETCH)

    st.caption(
        f"Orders are computed as frequency / shaft frequency ({shaft_hz} Hz). "
        "Shaded regions are the five order bands used as model features."
    )


# ---------------- TAB 3: FEATURES ----------------

def render_features_tab():
    """Feature table, mean-value charts and CSV download."""
    result = st.session_state.result

    if result is None:
        empty_state(
            "🧮",
            "No features extracted yet",
            "Run a diagnosis in the Diagnose tab to see the extracted features.",
        )
        return

    feature_df = result["feature_df"]

    st.markdown(f"#### Extracted features ({len(FEATURE_NAMES)} per window)")
    st.dataframe(feature_df.round(5), height=320, **STRETCH)

    st.download_button(
        "Download features (CSV)",
        data=feature_df.to_csv(index=False).encode("utf-8"),
        file_name="bearing_features.csv",
        mime="text/csv",
    )

    means = feature_df.mean()

    col_a, col_b = st.columns(2)

    with col_a:
        fig = go.Figure(
            go.Bar(
                x=TIME_FEATURES,
                y=[means[f] for f in TIME_FEATURES],
                marker_color=ACCENT,
            )
        )
        fig.update_layout(title="Time-domain features (mean)")
        st.plotly_chart(style_fig(fig, 320), **STRETCH)

    with col_b:
        fig = go.Figure(
            go.Bar(
                x=["0.5-2.5", "2.5-5.5", "5.5-10.5", "10.5-25", "25-60"],
                y=[means[f] for f in BAND_FEATURES],
                marker_color="#818CF8",
            )
        )
        fig.update_layout(
            title="Shaft-order energy ratio (mean)",
            xaxis_title="Order band",
        )
        st.plotly_chart(style_fig(fig, 320), **STRETCH)

    extra_a, extra_b = st.columns(2)
    extra_a.metric("Spectral centroid (orders)", f"{means['spectral_centroid_order']:.3f}")
    extra_b.metric("Spectral entropy", f"{means['spectral_entropy']:.3f}")

    with st.expander("Feature statistics across windows"):
        st.dataframe(feature_df.describe().T.round(5), **STRETCH)


# ---------------- TAB 4: ABOUT ----------------

def render_about_tab():
    """Project description and fault type reference."""
    st.markdown(
        f"""
        <div class="card">
            <h4>About this project</h4>
            <p>This app diagnoses rolling-element bearing condition from vibration
            data. The signal is cut into {WINDOW_SIZE}-sample windows, each window is
            converted into {len(FEATURE_NAMES)} time and frequency features, and a
            Random Forest trained on the CWRU bearing dataset classifies every window.
            The most common class across windows is the final diagnosis.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Fault types")
    cols = st.columns(3)
    descriptions = {
        "Healthy": "No defect on the bearing. The vibration shows low impulsiveness "
                   "and a stable spectrum.",
        "Inner Race": "A defect on the inner ring, which rotates with the shaft. "
                      "Produces periodic impacts that are amplitude-modulated "
                      "at shaft speed.",
        "Outer Race": "A defect on the stationary outer ring. Produces steady "
                      "periodic impacts as each rolling element passes the defect.",
    }
    for col, name in zip(cols, ["Healthy", "Inner Race", "Outer Race"]):
        style = CLASS_STYLE[name]
        with col:
            st.markdown(
                f"""
                <div class="card" style="border-top: 3px solid {style['color']};">
                    <h4>{style['icon']} {name}</h4>
                    <p>{descriptions[name]}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### Model and data details")
    details = pd.DataFrame(
        {
            "Item": [
                "Dataset",
                "Model",
                "Sampling rate",
                "Window size",
                "Features",
                "Decision rule",
            ],
            "Value": [
                "CWRU bearing dataset",
                "Random Forest (transfer_rf_cwru.pkl)",
                f"{FS:,} Hz",
                f"{WINDOW_SIZE:,} samples (non-overlapping)",
                "6 time-domain, 5 order-band energies, spectral centroid, spectral entropy",
                "Majority vote across windows",
            ],
        }
    )
    st.dataframe(details, hide_index=True, **STRETCH)


# ---------------- MAIN ----------------

def main():
    inject_css()
    init_state()
    render_header()

    shaft_hz, channel = render_sidebar()

    if model is None:
        st.error(f"Model file not found: {MODEL_PATH}")
        st.info("Place transfer_rf_cwru.pkl in the same folder as app.py.")
        st.stop()

    tab_diag, tab_signal, tab_features, tab_about = st.tabs(
        ["🔍 Diagnose", "📈 Signal Analysis", "🧮 Features", "ℹ️ About"]
    )

    with tab_diag:
        render_diagnose_tab(shaft_hz, channel)

    with tab_signal:
        render_analysis_tab(shaft_hz, channel)

    with tab_features:
        render_features_tab()

    with tab_about:
        render_about_tab()


main()
