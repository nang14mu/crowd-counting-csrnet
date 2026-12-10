"""Streamlit demo: đếm số người trong đám đông bằng CSRNet.

Chạy:
    streamlit run demo/app.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import density_overlay, list_checkpoints, load_model, predict, test_mae

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_LABELS = {
    "A": "Part A – đám đông dày đặc (ảnh từ Internet)",
    "B": "Part B – đường phố, mật độ thưa hơn",
}

st.set_page_config(page_title="Crowd Counting – CSRNet", layout="wide")


@st.cache_resource(show_spinner="Đang tải model...")
def get_model(checkpoint: str):
    return load_model(checkpoint, DEVICE)


st.title("Đếm số người trong đám đông với CSRNet")
st.caption(
    "Tải ảnh lên, model dự đoán bản đồ mật độ (density map); "
    "tổng giá trị của bản đồ là số người ước lượng."
)

with st.sidebar:
    st.header("Cấu hình")
    part = st.radio("Model", ["A", "B"], format_func=lambda p: MODEL_LABELS[p])
    ckpts = list_checkpoints(part)
    if not ckpts:
        st.error(f"Chưa có checkpoint trong checkpoints/part_{part}/<run>/model_best.pth.tar")
        st.stop()
    checkpoint = ckpts[0]  # best: lowest test MAE (see list_checkpoints)
    mae = test_mae(checkpoint)
    st.caption(f"Checkpoint: `{checkpoint.parent.name}`" + (f" · MAE test {mae:.1f}" if mae is not None else ""))
    max_side = st.select_slider(
        "Cạnh dài tối đa (px) khi suy luận",
        options=[512, 768, 1024, 1280, 1600],
        value=1024,
        help="Ảnh lớn hơn sẽ được thu nhỏ để chạy nhanh hơn trên CPU.",
    )
    alpha = st.slider("Độ đậm heatmap", 0.0, 1.0, 0.5, 0.05)
    st.markdown(f"Thiết bị: `{DEVICE}`")

uploads = st.file_uploader(
    "Chọn một hoặc nhiều ảnh", type=["jpg", "jpeg", "png", "bmp", "webp"], accept_multiple_files=True
)

if not uploads:
    st.info("Hãy tải ảnh đám đông lên để bắt đầu.")
    st.stop()

model = get_model(str(checkpoint))

for up in uploads:
    st.divider()
    st.subheader(up.name)
    img = Image.open(up)

    t0 = time.perf_counter()
    count, density, img_resized = predict(model, img, DEVICE, max_side)
    elapsed = time.perf_counter() - t0

    m1, m2, m3 = st.columns(3)
    m1.metric("Số người ước lượng", f"{count:,.0f}")
    m2.metric("Kích thước suy luận", f"{img_resized.width}×{img_resized.height}")
    m3.metric("Thời gian", f"{elapsed:.2f} s")

    c1, c2 = st.columns(2)
    c1.image(img_resized, caption="Ảnh gốc", width="stretch")
    c2.image(density_overlay(img_resized, density, alpha), caption="Bản đồ mật độ", width="stretch")
