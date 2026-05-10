import streamlit as st
import numpy as np
from PIL import Image
import io
import time
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import plotly.graph_objects as go
from scipy.fftpack import dct, idct
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# ─────────────────────────────────────────────
# 1. PAGE CONFIG & CUSTOM CSS
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="OptiMatrix | SVD vs DCT",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Space+Mono:wght@400;700&display=swap');

html, body, [class*="css"] {
    background-color: #0e1117;
    font-family: 'Inter', sans-serif;
    color: #c9d1d9;
}

h1, h2, h3 {
    color: #00d4ff !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 700;
}

[data-testid="stMetric"] {
    background: #1e2130;
    border-radius: 12px;
    border: 1px solid #3e4253;
    box-shadow: 0 4px 16px rgba(0,212,255,0.08);
    padding: 12px 16px;
}

[data-testid="stMetricLabel"] { color: #8b949e !important; }
[data-testid="stMetricValue"] { color: #00d4ff !important; font-weight: 700; }

.stButton > button {
    background: linear-gradient(45deg, #00d4ff, #008fb3) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }

.stDownloadButton > button {
    background: transparent !important;
    border: 1px solid #00d4ff !important;
    color: #00d4ff !important;
    border-radius: 8px !important;
    font-weight: 500;
    transition: background 0.2s;
}
.stDownloadButton > button:hover {
    background: rgba(0,212,255,0.1) !important;
}

[data-testid="stSidebar"] {
    background: #161825 !important;
    border-right: 1px solid #2d3147;
}

[data-testid="stExpander"] {
    background: #1e2130 !important;
    border: 1px solid #00d4ff33 !important;
    border-radius: 10px !important;
}

.stSlider > div > div { color: #00d4ff; }

hr { border-color: #00d4ff44 !important; }

@keyframes glowPulse {
    0%   { box-shadow: 0 0 10px #00d4ff44, 0 0 20px #00d4ff22; border-bottom-color: #00d4ff; }
    50%  { box-shadow: 0 0 24px #00d4ffaa, 0 0 48px #00d4ff44; border-bottom-color: #008fb3; }
    100% { box-shadow: 0 0 10px #00d4ff44, 0 0 20px #00d4ff22; border-bottom-color: #00d4ff; }
}

@keyframes gradBorder {
    0%   { border-bottom-color: #00d4ff; }
    50%  { border-bottom-color: #a855f7; }
    100% { border-bottom-color: #00d4ff; }
}

.hero-banner {
    width: 100%;
    background: linear-gradient(135deg, #0e1117 0%, #161825 50%, #0e1117 100%);
    border-bottom: 3px solid #00d4ff;
    border-radius: 16px;
    padding: 32px 40px 24px;
    margin-bottom: 24px;
    animation: glowPulse 3s ease-in-out infinite, gradBorder 4s ease-in-out infinite;
    text-align: center;
}

.hero-title {
    font-size: 3rem;
    font-weight: 800;
    color: #00d4ff;
    letter-spacing: -1px;
    margin-bottom: 6px;
    font-family: 'Inter', sans-serif;
}

.hero-subtitle {
    font-size: 1.1rem;
    color: #8b949e;
    margin-bottom: 18px;
    font-family: 'Space Mono', monospace;
}

.badge {
    display: inline-block;
    background: rgba(0,212,255,0.12);
    border: 1px solid #00d4ff66;
    border-radius: 20px;
    padding: 4px 16px;
    margin: 0 6px;
    font-size: 0.85rem;
    color: #00d4ff;
    font-family: 'Space Mono', monospace;
    letter-spacing: 1px;
}

.feature-card {
    background: #1e2130;
    border-top: 3px solid #00d4ff;
    border-radius: 12px;
    padding: 20px;
    margin: 8px 0;
    height: 100%;
}

.feature-card h3 { color: #00d4ff !important; font-size: 1.1rem; margin-bottom: 8px; }
.feature-card p { color: #8b949e; font-size: 0.9rem; line-height: 1.6; }

.info-card {
    background: #1e2130;
    border: 1px solid #00d4ff33;
    border-left: 3px solid #00d4ff;
    border-radius: 10px;
    padding: 16px 20px;
    font-size: 0.88rem;
    color: #a0aec0;
    line-height: 1.7;
}

.landing-card {
    background: linear-gradient(135deg, #161825, #1e2130);
    border: 1px solid #00d4ff33;
    border-radius: 16px;
    padding: 40px;
    text-align: center;
    margin: 24px auto;
}

.footer-text {
    text-align: center;
    color: #4a5568;
    font-size: 0.82rem;
    font-family: 'Space Mono', monospace;
    padding: 16px 0 8px;
}

.section-divider {
    border: none;
    height: 1px;
    background: linear-gradient(to right, transparent, #00d4ff55, transparent);
    margin: 24px 0;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# 3. CORE FUNCTIONS
# ─────────────────────────────────────────────

@st.cache_data
def apply_svd(matrix: np.ndarray, k: int):
    U, s, Vt = np.linalg.svd(matrix, full_matrices=False)
    reconstructed = (U[:, :k] * s[:k]) @ Vt[:k, :]
    return reconstructed, s


@st.cache_data
def apply_patch_svd(matrix: np.ndarray, k: int, patch_size: int):
    H, W = matrix.shape
    result = np.zeros_like(matrix, dtype=np.float64)
    for i in range(0, H, patch_size):
        for j in range(0, W, patch_size):
            patch = matrix[i:i+patch_size, j:j+patch_size].astype(np.float64)
            ph, pw = patch.shape
            k_p = min(k, min(ph, pw))
            if k_p < 1:
                result[i:i+patch_size, j:j+patch_size] = patch
                continue
            rec, _ = apply_svd(patch, k_p)
            result[i:i+patch_size, j:j+patch_size] = rec
    return result


@st.cache_data
def apply_dct_compress(matrix: np.ndarray, quality: int):
    H, W = matrix.shape
    mat = matrix.astype(np.float64)
    coeffs = dct(dct(mat.T, norm='ortho').T, norm='ortho')
    keep_h = max(1, int(H * quality / 100))
    keep_w = max(1, int(W * quality / 100))
    mask = np.zeros_like(coeffs)
    mask[:keep_h, :keep_w] = 1
    coeffs_filtered = coeffs * mask
    reconstructed = idct(idct(coeffs_filtered.T, norm='ortho').T, norm='ortho')
    return reconstructed, coeffs


def apply_hybrid(svd_result: np.ndarray, dct_result: np.ndarray, alpha: float):
    return alpha * svd_result + (1 - alpha) * dct_result


def get_metrics(original: np.ndarray, compressed: np.ndarray):
    orig = original.astype(np.float64)
    comp = np.clip(compressed, 0, 255).astype(np.float64)
    if orig.ndim == 2:
        psnr = peak_signal_noise_ratio(orig, comp, data_range=255)
        win = min(7, orig.shape[0], orig.shape[1])
        if win % 2 == 0:
            win -= 1
        win = max(win, 3)
        ssim = structural_similarity(orig, comp, data_range=255, win_size=win)
    else:
        psnr = peak_signal_noise_ratio(orig, comp, data_range=255)
        win = min(7, orig.shape[0], orig.shape[1])
        if win % 2 == 0:
            win -= 1
        win = max(win, 3)
        ssim = structural_similarity(orig, comp, data_range=255, win_size=win, channel_axis=2)
    return psnr, ssim


def get_storage_savings(h: int, w: int, k: int, channels: int = 1):
    svd_size = k * (h + w + 1) * channels
    orig_size = h * w * channels
    savings = max(0.0, (1 - svd_size / orig_size) * 100)
    return savings


def draw_patch_grid(image_array: np.ndarray, patch_size: int):
    fig, ax = plt.subplots(figsize=(7, 7))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#0e1117')
    ax.imshow(image_array, interpolation='nearest')
    H, W = image_array.shape[:2]
    for x in range(0, W, patch_size):
        ax.axvline(x, color='#00d4ff', linewidth=0.6, alpha=0.7)
    for y in range(0, H, patch_size):
        ax.axhline(y, color='#00d4ff', linewidth=0.6, alpha=0.7)
    ax.set_title(f"Patch Grid ({patch_size}×{patch_size})", color='#00d4ff', fontsize=12)
    ax.axis('off')
    plt.tight_layout(pad=0.5)
    return fig


def plot_singular_values(s_vals: np.ndarray, k_val: int, title: str = "Singular Value Decay"):
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#0e1117')
    n_show = min(200, len(s_vals))
    x = np.arange(1, n_show + 1)
    y = s_vals[:n_show]
    ax.semilogy(x, y, color='#00d4ff', linewidth=2, zorder=3)
    ax.fill_between(x, y, alpha=0.1, color='#00d4ff')
    ax.axvline(k_val, color='#ff4d4d', linestyle='--', linewidth=1.5, label=f'k = {k_val}')
    energy = float(np.sum(s_vals[:k_val]**2) / np.sum(s_vals**2) * 100)
    ax.annotate(f'Energy Retained: {energy:.1f}%',
                xy=(k_val, y[min(k_val-1, n_show-1)]),
                xytext=(k_val + n_show * 0.08, y[0] * 0.3),
                color='#ff4d4d', fontsize=9,
                arrowprops=dict(arrowstyle='->', color='#ff4d4d'))
    ax.set_xlabel('Singular Value Index', color='#8b949e')
    ax.set_ylabel('Magnitude (log scale)', color='#8b949e')
    ax.set_title(title, color='#00d4ff', fontsize=13, fontweight='bold')
    ax.tick_params(colors='#8b949e')
    for spine in ax.spines.values():
        spine.set_edgecolor('#3e4253')
    ax.legend(facecolor='#1e2130', edgecolor='#3e4253', labelcolor='#c9d1d9', fontsize=9)
    ax.grid(True, color='#2d3147', linewidth=0.5, alpha=0.6)
    plt.tight_layout(pad=0.5)
    return fig


def plot_dct_heatmap(channel_matrix: np.ndarray):
    coeffs = dct(dct(channel_matrix.astype(np.float64).T, norm='ortho').T, norm='ortho')
    log_coeffs = np.log1p(np.abs(coeffs))
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#0e1117')
    im = ax.imshow(log_coeffs, cmap='viridis', aspect='auto', interpolation='nearest')
    plt.colorbar(im, ax=ax, label='log(1 + |coeff|)', fraction=0.03, pad=0.04)
    ax.set_xlabel('Frequency u', color='#8b949e')
    ax.set_ylabel('Frequency v', color='#8b949e')
    ax.set_title('DCT Coefficient Heatmap', color='#00d4ff', fontsize=13, fontweight='bold')
    ax.tick_params(colors='#8b949e')
    for spine in ax.spines.values():
        spine.set_edgecolor('#3e4253')
    plt.tight_layout(pad=0.5)
    return fig


def compute_radar_scores(p_svd, s_svd, p_dct, s_dct, savings_svd, savings_dct, k_val, q_val, min_dim):
    svd_speed = max(20.0, 85.0 - (k_val / min_dim) * 60.0)
    dct_speed = 85.0
    artifact_svd = max(0.0, min(100.0, s_svd * 100))
    artifact_dct = max(0.0, min(100.0, s_dct * 100))
    svd_scores = [
        min(savings_svd, 100),
        min(p_svd / 50 * 100, 100),
        s_svd * 100,
        svd_speed,
        artifact_svd,
    ]
    dct_scores = [
        min(savings_dct, 100),
        min(p_dct / 50 * 100, 100),
        s_dct * 100,
        dct_speed,
        artifact_dct,
    ]
    return svd_scores, dct_scores


def plot_radar_chart(svd_scores, dct_scores):
    categories = ['Compression Ratio', 'PSNR Quality', 'Edge Preservation',
                  'Computation Speed', 'Artifact Suppression']
    cats = categories + [categories[0]]
    svd = svd_scores + [svd_scores[0]]
    dct_s = dct_scores + [dct_scores[0]]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=svd, theta=cats, fill='toself',
        name='SVD', line_color='#00d4ff',
        fillcolor='rgba(0,212,255,0.15)',
        line=dict(width=2.5)
    ))
    fig.add_trace(go.Scatterpolar(
        r=dct_s, theta=cats, fill='toself',
        name='DCT', line_color='#a855f7',
        fillcolor='rgba(168,85,247,0.15)',
        line=dict(width=2.5)
    ))
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        polar=dict(
            bgcolor='#1e2130',
            radialaxis=dict(visible=True, range=[0, 100], gridcolor='#3e4253',
                            tickfont=dict(color='#8b949e', size=9)),
            angularaxis=dict(gridcolor='#3e4253', tickfont=dict(color='#c9d1d9', size=10))
        ),
        legend=dict(bgcolor='#1e2130', bordercolor='#3e4253', font=dict(color='#c9d1d9')),
        margin=dict(l=60, r=60, t=40, b=40),
        height=420,
    )
    return fig


def img_to_bytes(arr: np.ndarray) -> bytes:
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=95)
    return buf.getvalue()


def process_channel(ch: np.ndarray, k: int, q: int, patch_mode: bool, patch_size: int):
    if patch_mode:
        svd_out = apply_patch_svd(ch, k, patch_size)
        s_vals = apply_svd(ch, k)[1]
    else:
        svd_out, s_vals = apply_svd(ch, k)
    dct_out, dct_coeffs = apply_dct_compress(ch, q)
    return svd_out, dct_out, s_vals, dct_coeffs


# ─────────────────────────────────────────────
# 2. SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📤 Upload & Controls")
    uploaded = st.file_uploader("Upload Image", type=['jpg', 'jpeg', 'png'],
                                label_visibility='collapsed')

    H, W = 256, 256  # defaults
    min_dim = 256

    if uploaded is not None:
        pil_img = Image.open(uploaded).convert('RGB')
        img_arr = np.array(pil_img)
        H, W = img_arr.shape[:2]
        min_dim = min(H, W)
        raw_kb = H * W * 3 / 1024
        st.markdown(f"""
        <div style="background:#1e2130;border-radius:8px;padding:10px 14px;margin:8px 0;
                    border:1px solid #3e4253;font-size:0.82rem;color:#8b949e;">
        📐 <b style="color:#00d4ff">{W} × {H}</b> px &nbsp;|&nbsp;
        🎨 3 channels &nbsp;|&nbsp;
        💾 ~<b style="color:#00d4ff">{raw_kb:.1f} KB</b> raw
        </div>""", unsafe_allow_html=True)

    st.divider()
    st.markdown("### 🔧 SVD Controls")
    k_default = max(1, int(min_dim * 0.1))
    k_val = st.slider("SVD Rank (k)", 1, max(1, min_dim), k_default,
                      help="Higher k = better quality, less compression")
    patch_mode = st.checkbox("Enable Patch-Based SVD")
    patch_size = 16
    if patch_mode:
        patch_size = st.selectbox("Patch Size (NxN)", [8, 16, 32, 64], index=1)

    channel_mode = st.checkbox("Channel-Selective Compression")
    k_r = k_g = k_b = k_val
    if channel_mode and uploaded is not None:
        k_r = st.slider("Rank for R channel", 1, min_dim, k_val)
        k_g = st.slider("Rank for G channel", 1, min_dim, k_val)
        k_b = st.slider("Rank for B channel", 1, min_dim, k_val)

    st.divider()
    st.markdown("### 🎛️ DCT Controls")
    q_val = st.slider("DCT Quality %", 1, 100, 20,
                      help="Higher % = better quality, less compression")

    st.divider()
    st.markdown("### 🔀 Hybrid Blend")
    alpha = st.slider("α — SVD weight", 0.0, 1.0, 0.5, 0.05,
                      help="1.0 = pure SVD, 0.0 = pure DCT")

    st.divider()
    st.markdown("### 🎬 Extras")
    show_anim = st.checkbox("Rank Reconstruction Animation")
    show_sv_plot = st.checkbox("Singular Value Decay Plot", value=True)
    show_dct_heatmap = st.checkbox("DCT Coefficient Heatmap", value=True)
    show_radar = st.checkbox("Radar Comparison Chart", value=True)
    show_patch_grid = False
    if patch_mode:
        show_patch_grid = st.checkbox("Show Patch Grid Overlay")


# ─────────────────────────────────────────────
# 4A. HERO BANNER
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">💠 OptiMatrix</div>
    <div class="hero-subtitle">Image Compression via SVD &amp; DCT — A Linear Algebra Lab</div>
    <span class="badge">U Σ Vᵀ</span>
    <span class="badge">DCT Basis</span>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────
if uploaded is None:
    # ── LANDING STATE ──────────────────────────
    st.markdown("""
    <div class="landing-card">
        <div style="font-size:3rem;margin-bottom:8px;">🖼️</div>
        <div style="font-size:1.4rem;color:#00d4ff;font-weight:700;margin-bottom:6px;">
            Upload an image to begin
        </div>
        <div style="color:#8b949e;font-size:0.95rem;">
            👈 Use the sidebar to upload a JPG or PNG and explore the lab
        </div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="feature-card">
            <h3>🔷 SVD Compression</h3>
            <p>Decomposes your image into U Σ Vᵀ and retains only the top-k singular values,
            capturing the most significant structural information.</p>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="feature-card">
            <h3>🟣 DCT Compression</h3>
            <p>Projects image data onto cosine frequency basis and zeroes high-frequency
            components — the principle behind JPEG compression.</p>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="feature-card">
            <h3>🔀 Hybrid Mode</h3>
            <p>Blend SVD and DCT outputs with a continuous α parameter for the best
            of both worlds — spatial fidelity meets frequency efficiency.</p>
        </div>""", unsafe_allow_html=True)

else:
    # ── PROCESSING ─────────────────────────────
    try:
        with st.spinner("⚙️ Computing matrix decompositions..."):

            img_arr = np.array(pil_img).astype(np.float64)

            if channel_mode:
                # Per-channel SVD with different ranks
                svd_r, _, s_r, _ = process_channel(img_arr[:,:,0], k_r, q_val, patch_mode, patch_size)
                svd_g, _, s_g, _ = process_channel(img_arr[:,:,1], k_g, q_val, patch_mode, patch_size)
                svd_b, dct_b, s_b, dct_coeffs = process_channel(img_arr[:,:,2], k_b, q_val, patch_mode, patch_size)
                svd_out = np.stack([svd_r, svd_g, svd_b], axis=2)
                # DCT: uniform quality
                dct_r, _ = apply_dct_compress(img_arr[:,:,0], q_val)
                dct_g, _ = apply_dct_compress(img_arr[:,:,1], q_val)
                dct_b, dct_coeffs = apply_dct_compress(img_arr[:,:,2], q_val)
                dct_out = np.stack([dct_r, dct_g, dct_b], axis=2)
                s_vals = s_r  # use R channel for main plots
            else:
                svd_r_raw, s_r, _, _ = process_channel(img_arr[:,:,0], k_val, q_val, patch_mode, patch_size)
                svd_g_raw, s_g, _, _ = process_channel(img_arr[:,:,1], k_val, q_val, patch_mode, patch_size)
                svd_b_raw, s_b, dct_coeffs_b_raw = (lambda: (
                    apply_patch_svd(img_arr[:,:,2], k_val, patch_size) if patch_mode else apply_svd(img_arr[:,:,2], k_val)[0],
                    apply_svd(img_arr[:,:,2], k_val)[1],
                    apply_dct_compress(img_arr[:,:,2], q_val)[1]
                ))()
                # simpler approach:
                if patch_mode:
                    ch0_svd = apply_patch_svd(img_arr[:,:,0], k_val, patch_size)
                    ch1_svd = apply_patch_svd(img_arr[:,:,1], k_val, patch_size)
                    ch2_svd = apply_patch_svd(img_arr[:,:,2], k_val, patch_size)
                    _, s_vals = apply_svd(img_arr[:,:,0], k_val)
                else:
                    ch0_svd, s_vals = apply_svd(img_arr[:,:,0], k_val)
                    ch1_svd, _ = apply_svd(img_arr[:,:,1], k_val)
                    ch2_svd, _ = apply_svd(img_arr[:,:,2], k_val)
                svd_out = np.stack([ch0_svd, ch1_svd, ch2_svd], axis=2)

                ch0_dct, dct_coeffs = apply_dct_compress(img_arr[:,:,0], q_val)
                ch1_dct, _ = apply_dct_compress(img_arr[:,:,1], q_val)
                ch2_dct, _ = apply_dct_compress(img_arr[:,:,2], q_val)
                dct_out = np.stack([ch0_dct, ch1_dct, ch2_dct], axis=2)

            hybrid_out = apply_hybrid(svd_out, dct_out, alpha)

            # Clip to uint8
            orig_uint8 = np.clip(img_arr, 0, 255).astype(np.uint8)
            svd_uint8 = np.clip(svd_out, 0, 255).astype(np.uint8)
            dct_uint8 = np.clip(dct_out, 0, 255).astype(np.uint8)
            hyb_uint8 = np.clip(hybrid_out, 0, 255).astype(np.uint8)

            # Metrics
            p_svd, s_svd = get_metrics(orig_uint8, svd_uint8)
            p_dct, s_dct = get_metrics(orig_uint8, dct_uint8)
            p_hybrid, s_hybrid = get_metrics(orig_uint8, hyb_uint8)

            savings = get_storage_savings(H, W, k_val, 3)
            savings_dct = max(0.0, (1 - (q_val / 100) ** 2) * 100)
            energy_pct = float(np.sum(s_vals[:k_val]**2) / np.sum(s_vals**2) * 100)

        # ── 4C. METRICS ROW ──────────────────────
        st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        mc1.metric("💾 Memory Saved (SVD)", f"{savings:.1f}%")
        mc2.metric("📡 SVD PSNR", f"{p_svd:.2f} dB")
        mc3.metric("📡 DCT PSNR", f"{p_dct:.2f} dB")
        mc4.metric("🔬 SSIM (SVD)", f"{s_svd:.3f}")
        mc5.metric("⚡ Energy Retained", f"{energy_pct:.1f}%")

        st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)

        # ── 4D. IMAGE COMPARISON ─────────────────
        st.subheader("📊 Image Comparison")
        ic1, ic2, ic3, ic4 = st.columns(4)
        with ic1:
            st.markdown("**📷 Original**")
            st.image(orig_uint8, use_container_width=True,
                     caption=f"Raw · {W}×{H} · {H*W*3/1024:.1f} KB")
        with ic2:
            lbl = "🔷 Patch SVD Output" if patch_mode else "🔷 SVD Output"
            st.markdown(f"**{lbl}**")
            st.image(svd_uint8, use_container_width=True,
                     caption=f"Rank-k={k_val} | PSNR={p_svd:.1f} dB")
            st.download_button("⬇️ Download SVD", img_to_bytes(svd_uint8),
                               "svd_compressed.jpg", mime="image/jpeg")
        with ic3:
            st.markdown("**🟣 DCT Output**")
            st.image(dct_uint8, use_container_width=True,
                     caption=f"Quality={q_val}% | PSNR={p_dct:.1f} dB")
            st.download_button("⬇️ Download DCT", img_to_bytes(dct_uint8),
                               "dct_compressed.jpg", mime="image/jpeg")
        with ic4:
            st.markdown(f"**🔀 Hybrid (α={alpha})**")
            st.image(hyb_uint8, use_container_width=True,
                     caption=f"Blend | PSNR={p_hybrid:.1f} dB")
            st.download_button("⬇️ Download Hybrid", img_to_bytes(hyb_uint8),
                               "hybrid_compressed.jpg", mime="image/jpeg")

        # ── 4E. PATCH GRID OVERLAY ───────────────
        if patch_mode and show_patch_grid:
            st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
            st.subheader("🔲 Patch Grid Overlay")
            pg_fig = draw_patch_grid(orig_uint8, patch_size)
            st.pyplot(pg_fig)
            plt.close(pg_fig)

        # ── 4F. CHANNEL-SELECTIVE HEATMAP ─────────
        if channel_mode:
            st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
            st.subheader("🌈 Channel-Selective Compression")
            ch_labels = [('R', k_r, s_r if 's_r' in dir() else s_vals),
                         ('G', k_g, s_g if 's_g' in dir() else s_vals),
                         ('B', k_b, s_b if 's_b' in dir() else s_vals)]
            cc1, cc2, cc3 = st.columns(3)
            for col, (ch_name, k_ch, s_ch) in zip([cc1, cc2, cc3], ch_labels):
                with col:
                    idx = {'R':0,'G':1,'B':2}[ch_name]
                    ch_comp = svd_uint8[:,:,idx]
                    st.image(ch_comp, caption=f"{ch_name} channel — k={k_ch}", use_container_width=True,
                             clamp=True)
                    fig_sv = plot_singular_values(s_ch, k_ch, title=f"{ch_name} Singular Values")
                    st.pyplot(fig_sv)
                    plt.close(fig_sv)

        # ── 4G. RANK RECONSTRUCTION ANIMATION ────
        if show_anim:
            st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
            st.subheader("🎬 Rank Reconstruction Animation")
            anim_placeholder = st.empty()
            rank_label = st.empty()
            frames = np.unique(np.linspace(1, k_val, min(20, k_val), dtype=int))
            for f in frames:
                c0, _ = apply_svd(img_arr[:,:,0], int(f))
                c1, _ = apply_svd(img_arr[:,:,1], int(f))
                c2, _ = apply_svd(img_arr[:,:,2], int(f))
                frame_img = np.clip(np.stack([c0,c1,c2], axis=2), 0, 255).astype(np.uint8)
                anim_placeholder.image(frame_img, use_container_width=True)
                rank_label.markdown(f"<center style='color:#00d4ff'>Rank = <b>{f}</b></center>",
                                    unsafe_allow_html=True)
                time.sleep(0.08)
            st.success("✅ Animation complete!")

        # ── 4H. SINGULAR VALUE DECAY PLOT ────────
        if show_sv_plot:
            st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
            st.subheader("📉 Singular Value Decay")
            sv_c1, sv_c2 = st.columns([2, 1])
            with sv_c1:
                fig_sv = plot_singular_values(s_vals, k_val)
                st.pyplot(fig_sv)
                plt.close(fig_sv)
            with sv_c2:
                st.markdown("""
                <div class="info-card">
                <b style="color:#00d4ff">What are Singular Values?</b><br><br>
                In SVD, a matrix <i>A = UΣVᵀ</i> is decomposed into orthogonal matrices
                <i>U</i> and <i>V</i>, and a diagonal matrix <i>Σ</i> whose entries
                (singular values σ₁ ≥ σ₂ ≥ … ≥ σᵣ) measure how much each <b>rank-1
                component</b> contributes to the image.<br><br>
                Retaining only the top <i>k</i> singular values discards low-energy
                directions — equivalent to projecting the image onto its most informative
                subspace. The <b>energy retained</b> is <i>Σσᵢ² / Σσ²</i>.
                </div>""", unsafe_allow_html=True)

        # ── 4I. DCT COEFFICIENT HEATMAP ──────────
        if show_dct_heatmap:
            st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
            st.subheader("🟣 DCT Coefficient Heatmap")
            ch_dct = img_arr[:,:,0]
            fig_dct = plot_dct_heatmap(ch_dct)
            st.pyplot(fig_dct)
            plt.close(fig_dct)
            with st.expander("📐 What does this heatmap tell us?"):
                st.markdown("""
                **Frequency Domain & Energy Concentration**

                The 2-D DCT transforms the image from pixel space into a *frequency basis*
                where each coefficient represents the contribution of a specific
                horizontal/vertical frequency to the image.

                - **Top-left corner** (low frequencies): contains most of the image's
                  energy — gradual colour transitions and large structures.
                - **Bottom-right corner** (high frequencies): carries fine detail and
                  noise — typically very small magnitudes.

                JPEG (and our DCT compressor) **zeroes out bottom-right coefficients**,
                exploiting the fact that human vision is far less sensitive to high-frequency
                content. Setting `quality = 20%` keeps only the top 20% of coefficients
                in each dimension, discarding ~96% of the coefficient grid while retaining
                most perceived visual quality.
                """)

        # ── 4J. RADAR CHART ───────────────────────
        if show_radar:
            st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
            st.subheader("📡 Method Comparison Radar")
            svd_scores, dct_scores = compute_radar_scores(
                p_svd, s_svd, p_dct, s_dct, savings, savings_dct, k_val, q_val, min_dim)
            fig_radar = plot_radar_chart(svd_scores, dct_scores)
            st.plotly_chart(fig_radar, use_container_width=True)

            ra1, ra2, ra3 = st.columns(3)
            with ra1:
                st.markdown("""
                <div class="info-card">
                <b style="color:#00d4ff">🔷 SVD wins at:</b><br>
                Spatial structure preservation for low-rank images; faces, smooth textures.
                Excellent when image data lies in a low-dimensional subspace.
                </div>""", unsafe_allow_html=True)
            with ra2:
                st.markdown("""
                <div class="info-card">
                <b style="color:#a855f7">🟣 DCT wins at:</b><br>
                Speed and generalisation. Frequency-domain sparsity means most natural images
                compress extremely well. This is why JPEG is the web standard.
                </div>""", unsafe_allow_html=True)
            with ra3:
                st.markdown("""
                <div class="info-card">
                <b style="color:#22c55e">🔀 Hybrid excels when:</b><br>
                You want tunable trade-offs. Blend α=0.7 for structure-heavy images,
                α=0.3 for textured or noisy images. Best of both worlds.
                </div>""", unsafe_allow_html=True)

        # ── 4K. COMPARISON TABLE ──────────────────
        st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
        st.subheader("🔎 Architectural Report")
        import pandas as pd
        table_data = {
            "Criteria": ["Math Principle", "Compression Type", "Artifact Type",
                         "Best For", "Industry Use", "Complexity"],
            "SVD": [
                "Matrix Factorisation (A = UΣVᵀ)",
                "Rank Reduction (global)",
                "Blurring / low-rank smearing",
                "Smooth images, faces, structured data",
                "Recommender systems, LSA, data science",
                "O(min(H,W)³) — computationally heavy",
            ],
            "DCT": [
                "Frequency Decomposition (cosine basis)",
                "Coefficient Thresholding (block-wise)",
                "Blocking artefacts at very low quality",
                "Natural images, video, web media",
                "JPEG, MP3, H.264, MPEG standards",
                "O(N log N) via FFT — very fast",
            ],
        }
        df = pd.DataFrame(table_data)
        st.dataframe(df, use_container_width=True, hide_index=True,
                     column_config={
                         "Criteria": st.column_config.TextColumn(width="medium"),
                         "SVD": st.column_config.TextColumn(width="large"),
                         "DCT": st.column_config.TextColumn(width="large"),
                     })

        # ── 4L. MATH EXPANDER ─────────────────────
        st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
        with st.expander("📐 Linear Algebra Deep Dive"):
            m1, m2 = st.columns([1, 1])
            with m1:
                st.latex(r"A = U \Sigma V^T")
            with m2:
                st.markdown("""
                **SVD Decomposition** — Any m×n matrix A can be written as the product of
                two orthogonal matrices U (m×m) and V (n×n) and a diagonal matrix Σ of
                non-negative singular values arranged in decreasing order.
                """)

            m3, m4 = st.columns([1, 1])
            with m3:
                st.latex(r"A_k = \sum_{i=1}^{k} \sigma_i u_i v_i^T")
            with m4:
                st.markdown("""
                **Rank-k Approximation** — Each term σᵢ uᵢ vᵢᵀ is a rank-1 outer product
                weighted by its singular value. Summing only the top k terms gives the
                **best rank-k approximation** of A in the Frobenius norm sense (Eckart–Young theorem).
                """)

            m5, m6 = st.columns([1, 1])
            with m5:
                st.latex(r"\text{Storage: } \frac{k(H + W + 1)}{H \cdot W} \times 100\%")
            with m6:
                st.markdown(f"""
                **Storage Formula** — SVD at rank k stores k columns of U (H values),
                k singular values, and k rows of Vᵀ (W values) per channel.
                At k={k_val}, this saves **{savings:.1f}%** over raw storage.
                """)

            m7, m8 = st.columns([1, 1])
            with m7:
                st.latex(r"X[k] = \sum_{n=0}^{N-1} x[n] \cos\!\left[\frac{\pi}{N}\!\left(n+\tfrac{1}{2}\right)k\right]")
            with m8:
                st.markdown("""
                **Discrete Cosine Transform (DCT-II)** — Transforms the signal from pixel
                space to frequency space using cosine basis functions. The 2-D extension
                applies this row-wise then column-wise, concentrating most image energy
                into a small number of low-frequency coefficients.
                """)

            m9, m10 = st.columns([1, 1])
            with m9:
                st.latex(r"\text{Hybrid} = \alpha \cdot A_{\text{SVD}} + (1-\alpha) \cdot A_{\text{DCT}}")
            with m10:
                st.markdown(f"""
                **Hybrid Blend** — A convex combination (α ∈ [0,1]) of the SVD and DCT
                outputs. At α={alpha}, the hybrid leans {'toward SVD' if alpha > 0.5 else 'toward DCT' if alpha < 0.5 else 'equally on both'}.
                This is not a standard codec but a useful research/teaching tool.
                """)

    except Exception as e:
        st.error(f"❌ Processing error: {e}")
        st.exception(e)


# ─────────────────────────────────────────────
# 6. FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<hr style="border:none;height:1px;background:linear-gradient(to right,transparent,#00d4ff55,transparent);margin:32px 0 16px;">
<div class="footer-text">
    <b style="color:#00d4ff">OptiMatrix</b> &nbsp;|&nbsp;
    Team: <b>The Stalwarts</b> &nbsp;|&nbsp;
    Engineering Through Linear Algebra &nbsp;|&nbsp; 2025–26
    <br><br>
    <span style="font-size:0.75rem;color:#3e4253;">
    Built with Streamlit · NumPy · SciPy · scikit-image · Matplotlib · Plotly
    </span>
</div>
""", unsafe_allow_html=True)