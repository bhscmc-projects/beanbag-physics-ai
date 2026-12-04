"""
app.py: 中一科學「實驗 5.2：研究向上拋豆袋的勢能與動能」
- 全平台深淺雙色主題完美適配（側邊欄標籤與內文黑底自動切換亮白色）
- 播放按鈕容器設定 overflow: visible，完整顯示圓角方形與金色光暈，絕不裁切
- 單一 key 按鈕架構，無幽靈按鈕堆疊
- 預設第 0 幀、左側欄常駐展開、圖示絕對居中
- 採用固定 st.empty() 槽位 + 單次 while 迴圈原地更新影格與紅色進度條，徹底消除雙影、閃爍、雲端白屏及進度條卡在 0 的問題
"""

import os
import io
import base64
import tempfile
import time
import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

from tracker import BeanbagTracker
from physics import (
    smooth_and_interpolate,
    calculate_real_frame_physics,
    get_f1_stage_info
)

st.set_page_config(
    page_title="實驗 5.2：研究向上拋豆袋的勢能與動能",
    layout="wide",
    initial_sidebar_state="expanded"
)


# 輔助函式：安全注入純 HTML/CSS
def render_html(html_str: str):
    clean_lines = [line.strip() for line in html_str.splitlines() if line.strip()]
    st.markdown("\n".join(clean_lines), unsafe_allow_html=True)


def render_html_to_slot(slot, html_str: str):
    clean_lines = [line.strip() for line in html_str.splitlines() if line.strip()]
    slot.markdown("\n".join(clean_lines), unsafe_allow_html=True)


# ---------------- 全局 CSS 樣式 (深淺主題無縫相容) ----------------
render_html("""
<style>
/* 全局基底字體 */
html, body, [class*="css"] {
    font-size: 1.05rem !important;
}

/* 關閉 Streamlit 執行期間的半透明淡化動畫，消除閃爍 */
[data-stale="true"],
[stale-data="true"],
[data-testid="stVerticalBlock"] [data-stale="true"] {
    opacity: 1 !important;
    transition: none !important;
}

/* 隱藏頂部彩虹裝飾條與多餘部署按鈕 */
[data-testid="stDecoration"] {
    display: none !important;
    visibility: hidden !important;
}
#MainMenu {
    display: none !important;
    visibility: hidden !important;
}
header [data-testid="stHeaderActionElements"],
header [data-testid="stToolbar"],
.stForkButton,
.stAppDeployButton {
    display: none !important;
    visibility: hidden !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
}
footer {
    display: none !important;
    visibility: hidden !important;
}

/* ---------------- 標題與全局字體：自適應主題顏色 ---------------- */
h1 {
    font-size: 2.0rem !important;
    font-weight: 800 !important;
    color: inherit !important;
    margin-bottom: 0.2rem !important;
}
.sub-caption {
    font-size: 1.10rem !important;
    opacity: 0.75 !important;
    color: inherit !important;
    margin-bottom: 0.8rem !important;
}

/* 側邊欄文字：繼承原生主題色，杜絕深藍色看不清問題 */
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: inherit !important;
}

/* 播放進度文字 */
.play-progress-label {
    font-size: 1.12rem !important;
    font-weight: 700 !important;
    color: inherit !important;
    margin-top: 10px !important;
    margin-bottom: 4px !important;
}
.play-progress-label b {
    color: #ef4444 !important; /* 紅色高亮，黑底白底皆清晰耀眼 */
    font-size: 1.25rem !important;
}
.play-progress-hint {
    opacity: 0.75 !important;
    color: inherit !important;
    font-size: 0.95rem !important;
    font-weight: 500 !important;
}

/* 首頁指引卡片：半透明冰藍底色，無論黑底白底都好看 */
.custom-guide-card {
    background-color: rgba(2, 132, 199, 0.08) !important;
    border: 1.5px solid rgba(2, 132, 199, 0.35) !important;
    border-left: 5px solid #0284c7 !important;
    border-radius: 10px !important;
    padding: 14px 18px !important;
    margin: 18px 0 !important;
    display: flex !important;
    align-items: center !important;
    gap: 12px !important;
}
.custom-guide-text {
    color: inherit !important;
    font-size: 1.05rem !important;
    font-weight: 700 !important;
}

/* 針對深色主題 (Dark Mode) 的強化亮度規則 */
@media (prefers-color-scheme: dark) {
    h1, 
    .play-progress-label, 
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #f8fafc !important; /* 純白明亮字體 */
    }
    .sub-caption, .play-progress-hint {
        color: #94a3b8 !important; /* 淺灰次要文字 */
    }
}

/* ---------------- 側邊欄永久固定展開 ---------------- */
[data-testid="stSidebarCollapseButton"],
button[data-testid="stSidebarCollapseButton"],
div[data-testid="stSidebarHeader"] button,
header [data-testid="stSidebarCollapsedControl"],
div[data-testid="collapsedControl"] {
    display: none !important;
    visibility: hidden !important;
}

section[data-testid="stSidebar"] {
    display: block !important;
    visibility: visible !important;
    transform: none !important;
    margin-left: 0 !important;
    min-width: 310px !important;
    max-width: 360px !important;
    width: 320px !important;
    position: relative !important;
    z-index: 100 !important;
    box-shadow: 2px 0 10px rgba(0, 0, 0, 0.08) !important;
}

section[data-testid="stSidebar"] > div:first-child {
    transform: none !important;
    margin-left: 0 !important;
    width: 100% !important;
}

/* ---------------- 頂部 5 個微調按鈕 ---------------- */
div[data-testid="stButton"] button {
    min-height: 42px !important;
    height: auto !important;
    padding: 5px 3px !important;
    border-radius: 10px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    line-height: 1.25 !important;
}

div[data-testid="stButton"] button p {
    font-size: 0.92rem !important;
    font-weight: 700 !important;
    line-height: 1.2 !important;
    text-align: center !important;
    white-space: normal !important;
    word-break: break-word !important;
    margin: 0 !important;
    padding: 0 !important;
}

@media screen and (max-width: 1024px) {
    div[data-testid="stButton"] button {
        min-height: 40px !important;
        padding: 4px 2px !important;
    }
    div[data-testid="stButton"] button p {
        font-size: 0.82rem !important;
        letter-spacing: -0.3px !important;
    }
}

/* ---------------- 播放 / 暫停按鈕容器 (徹底解決邊界裁剪問題) ---------------- */
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stSlider"]) > div:first-child,
div[data-testid="stHorizontalBlock"]:has(.live-red-slider) > div:first-child {
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    overflow: visible !important; /* 關鍵：絕不裁剪光暈與下邊框 */
    min-height: 52px !important;
}

div[data-testid="stHorizontalBlock"]:has(div[data-testid="stSlider"]) > div:first-child > div,
div[data-testid="stHorizontalBlock"]:has(.live-red-slider) > div:first-child > div,
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stSlider"]) > div:first-child div[data-testid="stButton"],
div[data-testid="stHorizontalBlock"]:has(.live-red-slider) > div:first-child div[data-testid="stButton"] {
    overflow: visible !important;
    margin: 0 !important;
    padding: 0 !important;
}

.st-key-btn_play_toggle button {
    position: relative !important;
    background: linear-gradient(135deg, #d49a5b 0%, #8c531b 100%) !important;
    background-color: #b8824f !important;
    color: #ffffff !important;
    border: 2.5px solid #fde68a !important;
    border-radius: 14px !important;
    width: 48px !important;
    height: 48px !important;
    min-height: 48px !important;
    max-height: 48px !important;
    min-width: 48px !important;
    max-width: 48px !important;
    padding: 0 !important;
    margin: 0 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    box-shadow: 0 0 16px rgba(212, 154, 91, 0.75), 0 4px 10px rgba(0, 0, 0, 0.5) !important;
    cursor: pointer !important;
    transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
    flex-shrink: 0 !important;
    box-sizing: border-box !important;
    overflow: visible !important; /* 確保陰影完好無損 */
}

.st-key-btn_play_toggle button:hover {
    transform: scale(1.08) !important;
    background: linear-gradient(135deg, #e4aa6b 0%, #9e5f22 100%) !important;
    border-color: #ffffff !important;
    box-shadow: 0 0 22px rgba(228, 170, 107, 0.95), 0 6px 14px rgba(0, 0, 0, 0.6) !important;
}

.st-key-btn_play_toggle button p {
    color: #ffffff !important;
    font-size: 1.30rem !important;
    font-weight: 800 !important;
    line-height: 1 !important;
    margin: 0 !important;
    padding: 0 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    text-indent: 2px !important;
}

/* 暫停狀態 (type="secondary") 使用純 CSS 繪製雙豎線 */
.st-key-btn_play_toggle button[data-testid="stBaseButton-secondary"] *,
.st-key-btn_play_toggle button[kind="secondary"] * {
    display: none !important;
    visibility: hidden !important;
}
.st-key-btn_play_toggle button[data-testid="stBaseButton-secondary"]::after,
.st-key-btn_play_toggle button[kind="secondary"]::after {
    content: "" !important;
    position: absolute !important;
    top: 50% !important;
    left: 50% !important;
    transform: translate(-50%, -50%) !important;
    width: 14px !important;
    height: 18px !important;
    border-left: 5px solid #ffffff !important;
    border-right: 5px solid #ffffff !important;
    box-sizing: border-box !important;
    pointer-events: none !important;
}

/* ---------------- 紅色滑桿 (暫停與播放時位置、長度、粗細、上方數字 100% 完全一致) ---------------- */
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stSlider"]),
div[data-testid="stHorizontalBlock"]:has(.live-red-slider) {
    align-items: center !important;
    overflow: visible !important;
}

div[data-testid="stHorizontalBlock"]:has(div[data-testid="stSlider"]) > div:nth-child(2),
div[data-testid="stHorizontalBlock"]:has(.live-red-slider) > div:nth-child(2),
div[data-testid="stElementContainer"]:has(div[data-testid="stSlider"]),
div[data-testid="stElementContainer"]:has(.live-red-slider) {
    overflow: visible !important;
}

div[data-testid="stSlider"] {
    height: 48px !important;
    min-height: 48px !important;
    margin: 0 0 0 20px !important;
    padding: 0 !important;
    width: calc(100% - 20px) !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
    box-sizing: border-box !important;
    overflow: visible !important;
}

div[data-testid="stSlider"] [data-testid="stSliderTickBar"] {
    display: none !important;
}

div[data-testid="stSlider"] div[data-baseweb="slider"] {
    padding: 0 !important;
    margin: 0 !important;
    width: 100% !important;
}

div[data-testid="stSlider"] div[data-baseweb="slider"] > div:first-child {
    padding-top: 0px !important;
    padding-bottom: 0px !important;
    height: 28px !important;
    display: flex !important;
    align-items: center !important;
}

div[data-testid="stSlider"] div[data-baseweb="slider"] > div:first-child > div {
    height: 8px !important;
    border-radius: 4px !important;
}

div[data-testid="stSlider"] [role="slider"] {
    width: 20px !important;
    height: 20px !important;
    background-color: #ef4444 !important;
    box-shadow: 0 0 12px rgba(239, 68, 68, 0.85) !important;
}

div[data-testid="stMarkdownContainer"]:has(.live-red-slider) {
    margin: 0 !important;
    padding: 0 !important;
    width: 100% !important;
    overflow: visible !important;
}

.live-red-slider {
    height: 48px !important;
    min-height: 48px !important;
    margin: 0 0 0 20px !important;
    padding: 0 !important;
    width: calc(100% - 20px) !important;
    display: flex !important;
    align-items: center !important;
    box-sizing: border-box !important;
    overflow: visible !important;
}
.live-red-slider-track {
    position: relative;
    width: 100%;
    height: 8px;
    background-color: rgba(148, 163, 184, 0.35);
    border-radius: 4px;
    overflow: visible !important;
}
.live-red-slider-fill {
    height: 8px;
    background-color: #ef4444;
    border-radius: 4px;
}
.live-red-slider-thumb {
    position: absolute;
    top: 50%;
    transform: translate(-50%, -50%);
    width: 20px;
    height: 20px;
    border-radius: 50%;
    background-color: #ef4444;
    box-shadow: 0 0 12px rgba(239, 68, 68, 0.85);
}
.live-red-slider-value {
    position: absolute;
    top: -22px;
    left: 50%;
    transform: translateX(-50%);
    color: #ef4444;
    font-size: 0.875rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    line-height: 1;
    white-space: nowrap;
    pointer-events: none;
}

/* 側邊數據看板 */
.side-card-compact {
    background-color: #0f172a;
    border-radius: 12px;
    padding: 12px 14px;
    border: 1.5px solid #334155;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
    display: flex;
    flex-direction: column;
    gap: 9px;
    width: 100%;
    box-sizing: border-box;
}
.side-item-compact {
    background-color: #1e293b;
    border-radius: 8px;
    padding: 9px 12px;
    border-left: 4px solid #38bdf8;
    box-sizing: border-box;
    overflow: hidden;
}

.side-row-layout {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    width: 100%;
    box-sizing: border-box;
}
.side-text-col {
    flex: 0 0 46%;
    min-width: 110px;
}
.side-bar-col {
    flex: 1;
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: 3px;
    box-sizing: border-box;
}
.side-label {
    font-size: 0.90rem;
    color: #94a3b8;
    font-weight: 600;
    margin-bottom: 1px;
}
.side-val-main {
    font-size: 1.35rem;
    font-weight: 800;
    line-height: 1.15;
}
.side-val-sub {
    font-size: 0.82rem;
    color: #cbd5e1;
    font-weight: 500;
    margin-top: 1px;
}

.meter-bar-track {
    width: 100%;
    height: 11px;
    background-color: #0b1120;
    border: 1px solid #334155;
    border-radius: 6px;
    overflow: hidden;
    position: relative;
    box-sizing: border-box;
    box-shadow: inset 0 1px 3px rgba(0, 0, 0, 0.6);
}
.meter-bar-fill {
    height: 100%;
    border-radius: 5px;
    transition: width 0.10s ease-out;
}
.meter-bar-scale {
    display: flex;
    justify-content: space-between;
    font-size: 0.66rem;
    color: #64748b;
    font-weight: 600;
    padding: 0 1px;
    line-height: 1;
    margin-top: 1px;
}
.side-badge {
    background-color: #0b1120;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 2px 8px;
    color: #94a3b8;
    font-size: 0.84rem;
    font-weight: 700;
    white-space: nowrap;
}
</style>
""")


# ---------------- 側邊欄：唯一的影片上傳介面 ----------------
st.sidebar.title("📁 實驗影片上傳")
uploaded_file = st.sidebar.file_uploader(
    "請上傳 iPad 拍攝的慢動作影片 (.MOV / .MP4)",
    type=["mov", "mp4"]
)

# ---------------- 主標題 ----------------
st.title("實驗 5.2：研究向上拋豆袋的勢能與動能")
render_html('<div class="sub-caption">中一科學單元五：能量轉換與守恆 | 100% 逐幀真實數據分析</div>')

# ---------------- 未上傳時的主頁面 (極簡乾淨單行指引) ----------------
if uploaded_file is None:
    for k in [
        "cached_frames", "cached_fps", "cached_trajectory",
        "cached_smoothed_y", "cached_physics_data", "cached_file_id",
        "cached_annotated_b64", "current_frame", "video_slider"
    ]:
        if k in st.session_state:
            del st.session_state[k]

    st.markdown("""
    <div class="custom-guide-card">
        <span style="font-size: 1.4rem; line-height: 1;">👈</span>
        <span class="custom-guide-text">
            請於左側欄上傳實驗慢動作影片 (.MOV / .MP4)
        </span>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

file_id = f"upload_{uploaded_file.name}_{uploaded_file.size}"
video_bytes = uploaded_file.getvalue()


# ---------------- 分析影片 (僅在更換新影片時執行一次) ----------------
if "cached_file_id" not in st.session_state or st.session_state.cached_file_id != file_id:
    for k in [
        "cached_frames", "cached_fps", "cached_trajectory",
        "cached_smoothed_y", "cached_physics_data", "cached_annotated_b64",
        "current_frame", "video_slider"
    ]:
        if k in st.session_state:
            del st.session_state[k]
    import gc
    gc.collect()

    with st.spinner("🤖 AI 正在逐幀提取物體真實像素座標，計算勢能與動能 (分析約需 3~5 秒)..."):
        ext = os.path.splitext(uploaded_file.name)[1].lower()
        if ext not in [".mp4", ".mov"]:
            ext = ".mp4"

        video_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tfile:
                tfile.write(video_bytes)
                video_path = tfile.name

            tracker = BeanbagTracker()
            raw_frames, fps, trajectory = tracker.track_video(video_path, method="HSV")
        finally:
            if video_path and os.path.exists(video_path):
                try:
                    os.remove(video_path)
                except Exception:
                    pass

        if len(raw_frames) == 0:
            st.error("無法解析影片，請確認影片格式為支援的 MP4/MOV。")
            st.stop()

        smoothed_y = smooth_and_interpolate(trajectory["y"], trajectory["valid"])
        physics_data = calculate_real_frame_physics(smoothed_y, trajectory["valid"], fps)

        st.session_state.cached_frames = raw_frames
        st.session_state.cached_fps = fps
        st.session_state.cached_trajectory = trajectory
        st.session_state.cached_smoothed_y = smoothed_y
        st.session_state.cached_physics_data = physics_data
        st.session_state.cached_annotated_b64 = {}
        st.session_state.cached_file_id = file_id
        # 新上傳影片固定由第 0 幀開始
        st.session_state.current_frame = 0
        st.session_state.is_playing = False

# 讀取快取數據
frames = st.session_state.cached_frames
fps = st.session_state.cached_fps
trajectory = st.session_state.cached_trajectory
smoothed_y = st.session_state.cached_smoothed_y
physics_data = st.session_state.cached_physics_data

if "cached_annotated_b64" not in st.session_state:
    st.session_state.cached_annotated_b64 = {}

total_frames = len(frames)
start_f = physics_data["start_f"]
apex_f = physics_data["apex_f"]
end_f = physics_data["end_f"]


def get_frame_b64(f_idx: int) -> str:
    """繪製標記並快取 Base64 JPEG"""
    cache = st.session_state.cached_annotated_b64
    if f_idx in cache:
        return cache[f_idx]

    curr_frame_rgb = frames[f_idx].copy()
    pil_img = Image.fromarray(curr_frame_rgb)
    draw = ImageDraw.Draw(pil_img)

    cx = int(trajectory["x"][f_idx])
    cy = int(smoothed_y[f_idx])
    r = int(trajectory["radius"][f_idx]) if trajectory["radius"][f_idx] > 0 else 24

    draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], outline="#00ffff", width=4)

    cur_speed = physics_data["speed_pct"][f_idx]
    arrow_len = int((cur_speed / 100.0) * 80)
    if start_f <= f_idx < apex_f and arrow_len > 8:
        draw.line([(cx, cy), (cx, cy - arrow_len)], fill="#3b82f6", width=5)
        draw.polygon([(cx, cy - arrow_len - 8), (cx - 8, cy - arrow_len + 4), (cx + 8, cy - arrow_len + 4)], fill="#3b82f6")
    elif apex_f < f_idx <= end_f and arrow_len > 8:
        draw.line([(cx, cy), (cx, cy + arrow_len)], fill="#3b82f6", width=5)
        draw.polygon([(cx, cy + arrow_len + 8), (cx - 8, cy + arrow_len - 4), (cx + 8, cy + arrow_len - 4)], fill="#3b82f6")
    elif f_idx == apex_f:
        draw.ellipse([(cx - 10, cy - 10), (cx + 10, cy + 10)], fill="#eab308")

    buffered = io.BytesIO()
    pil_img.save(buffered, format="JPEG", quality=78)
    b64 = base64.b64encode(buffered.getvalue()).decode()
    cache[f_idx] = b64
    return b64


def render_progress(slot, f_idx: int):
    progress_ratio = float(f_idx) / float(max(1, total_frames - 1))
    progress_ratio = min(1.0, max(0.0, progress_ratio))
    render_html_to_slot(
        slot,
        f'<div class="play-progress-label">🎥 播放進度：第 <b>{f_idx}</b> / {total_frames - 1} 幀 ({int(progress_ratio * 100)}%) '
        f'<span class="play-progress-hint">（可直接拖動滑桿跳轉影格）</span></div>'
    )


def render_live_slider(slot, f_idx: int):
    pct = (float(f_idx) / float(max(1, total_frames - 1))) * 100.0
    pct = min(100.0, max(0.0, pct))
    render_html_to_slot(
        slot,
        f'''
        <div class="live-red-slider">
            <div class="live-red-slider-track">
                <div class="live-red-slider-fill" style="width: {pct:.2f}%;"></div>
                <div class="live-red-slider-thumb" style="left: {pct:.2f}%;">
                    <span class="live-red-slider-value">{f_idx}</span>
                </div>
            </div>
        </div>
        '''
    )


def render_video(slot, f_idx: int):
    img_b64 = get_frame_b64(f_idx)
    render_html_to_slot(
        slot,
        f'''
        <div style="display: flex; justify-content: center; width: 100%;">
            <img decoding="sync" src="data:image/jpeg;base64,{img_b64}"
                 style="max-height: 560px; width: 100%; object-fit: contain; border-radius: 14px; background-color: #0b1120;" />
        </div>
        '''
    )


def render_panel(slot, f_idx: int):
    cur_h = physics_data["Ep"][f_idx]
    cur_speed = physics_data["speed_pct"][f_idx]
    cur_total = physics_data["Total"][f_idx]
    stage_name, speed_desc, height_desc = get_f1_stage_info(f_idx, start_f, apex_f, end_f)
    total_desc = "保持守恆 (100%)" if cur_total > 5 else "靜止於手中 (0%)"

    h_bar_pct = max(0.0, min(100.0, float(cur_h)))
    speed_bar_pct = max(0.0, min(100.0, float(cur_speed)))
    total_bar_pct = max(0.0, min(100.0, float(cur_total)))

    render_html_to_slot(slot, f"""
    <div class="side-card-compact">
        <div class="side-item-compact" style="border-left-color: #f43f5e;">
            <div class="side-row-layout">
                <div class="side-text-col" style="flex: 1;">
                    <div class="side-label">📍 運動階段</div>
                    <div class="side-val-main" style="color: #f8fafc;">{stage_name}</div>
                </div>
                <div class="side-badge">第 {f_idx} 幀</div>
            </div>
        </div>
        <div class="side-item-compact" style="border-left-color: #ef4444;">
            <div class="side-row-layout">
                <div class="side-text-col">
                    <div class="side-label">📏 勢能 Ep（高度）</div>
                    <div class="side-val-main" style="color: #ef4444;">{cur_h:.0f}%</div>
                    <div class="side-val-sub">{height_desc}</div>
                </div>
                <div class="side-bar-col">
                    <div class="meter-bar-track">
                        <div class="meter-bar-fill" style="width: {h_bar_pct:.1f}%; background: linear-gradient(90deg, #f87171, #ef4444);"></div>
                    </div>
                    <div class="meter-bar-scale">
                        <span>0%</span>
                        <span>50%</span>
                        <span>100%</span>
                    </div>
                </div>
            </div>
        </div>
        <div class="side-item-compact" style="border-left-color: #3b82f6;">
            <div class="side-row-layout">
                <div class="side-text-col">
                    <div class="side-label">⚡ 動能 Ek（速率）</div>
                    <div class="side-val-main" style="color: #3b82f6;">{cur_speed:.0f}%</div>
                    <div class="side-val-sub">{speed_desc}</div>
                </div>
                <div class="side-bar-col">
                    <div class="meter-bar-track">
                        <div class="meter-bar-fill" style="width: {speed_bar_pct:.1f}%; background: linear-gradient(90deg, #60a5fa, #3b82f6);"></div>
                    </div>
                    <div class="meter-bar-scale">
                        <span>0%</span>
                        <span>50%</span>
                        <span>100%</span>
                    </div>
                </div>
            </div>
        </div>
        <div class="side-item-compact" style="border-left-color: #10b981;">
            <div class="side-row-layout">
                <div class="side-text-col">
                    <div class="side-label">🔄 總機械能 (Total)</div>
                    <div class="side-val-main" style="color: #e2e8f0;">{cur_total:.0f}%</div>
                    <div class="side-val-sub">{total_desc}</div>
                </div>
                <div class="side-bar-col">
                    <div class="meter-bar-track">
                        <div class="meter-bar-fill" style="width: {total_bar_pct:.1f}%; background: linear-gradient(90deg, #34d399, #10b981);"></div>
                    </div>
                    <div class="meter-bar-scale">
                        <span>0%</span>
                        <span>50%</span>
                        <span>100%</span>
                    </div>
                </div>
            </div>
        </div>
    </div>
    """)


# ---------------- 播放狀態與控制函式 ----------------
if "current_frame" not in st.session_state or st.session_state.current_frame >= total_frames:
    st.session_state.current_frame = 0

if "is_playing" not in st.session_state:
    st.session_state.is_playing = False


def jump_to_frame(target_frame):
    st.session_state.current_frame = int(target_frame)
    st.session_state.is_playing = False


def step_frame(step_amount):
    st.session_state.current_frame = max(0, min(total_frames - 1, st.session_state.current_frame + step_amount))
    st.session_state.is_playing = False


def start_playback():
    if st.session_state.current_frame >= total_frames - 1:
        st.session_state.current_frame = 0
    st.session_state.is_playing = True


def stop_playback():
    st.session_state.is_playing = False


def on_slider_change():
    st.session_state.current_frame = int(st.session_state.video_slider)
    st.session_state.is_playing = False


# ---------------- 5 個微調按鈕 ----------------
b1, b2, b3, b4, b5 = st.columns([1.15, 0.85, 1.45, 0.85, 1.15])
with b1:
    st.button("⏮ 剛拋出", on_click=jump_to_frame, args=(start_f,), use_container_width=True)
with b2:
    st.button("◀ 較前", on_click=step_frame, args=(-1,), use_container_width=True)
with b3:
    st.button("⊙ 最高點 (速率=0)", on_click=jump_to_frame, args=(apex_f,), use_container_width=True)
with b4:
    st.button("較後 ▶", on_click=step_frame, args=(1,), use_container_width=True)
with b5:
    st.button("⏭ 接住豆袋", on_click=jump_to_frame, args=(end_f,), use_container_width=True)


# ---------------- 固定槽位佈局 ----------------
progress_slot = st.empty()
render_progress(progress_slot, st.session_state.current_frame)

col_play, col_slider = st.columns([1.1, 15], gap="small")
with col_play:
    if st.session_state.is_playing:
        st.button("⏸", on_click=stop_playback, key="btn_play_toggle", type="secondary")
    else:
        st.button("▶", on_click=start_playback, key="btn_play_toggle", type="primary")

with col_slider:
    if st.session_state.is_playing:
        selected_f = st.session_state.current_frame
        slider_slot = st.empty()
        render_live_slider(slider_slot, selected_f)
    else:
        st.session_state.video_slider = st.session_state.current_frame
        selected_f = st.slider(
            "影片影格時間軸",
            min_value=0,
            max_value=total_frames - 1,
            key="video_slider",
            on_change=on_slider_change,
            label_visibility="collapsed"
        )

col_video, col_panel = st.columns([1, 1], gap="medium")
with col_video:
    video_slot = st.empty()
    render_video(video_slot, selected_f)

with col_panel:
    panel_slot = st.empty()
    render_panel(panel_slot, selected_f)


# ---------------- 單次迴圈原地推播播放 (安全、零白屏、零雙影、進度條同步移動) ----------------
if st.session_state.is_playing:
    while st.session_state.is_playing and st.session_state.current_frame < total_frames - 1:
        time.sleep(0.10)
        st.session_state.current_frame += 1
        cur_f = st.session_state.current_frame
        render_progress(progress_slot, cur_f)
        render_live_slider(slider_slot, cur_f)
        render_video(video_slot, cur_f)
        render_panel(panel_slot, cur_f)

    # 播到最後一幀後自動停低，並重整一次切回可拖動滑桿與 ▶ 按鈕
    st.session_state.is_playing = False
    st.rerun()