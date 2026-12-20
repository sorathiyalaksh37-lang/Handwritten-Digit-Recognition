"""Streamlit web interface for Handwritten Digit Recognition (Phase 7 — Step 7.7)."""

import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError
import streamlit as st
from streamlit_drawable_canvas import st_canvas
import torch

from src.predict import load_model, predict_digit
from src.preprocessing import preprocess_image

CHECKPOINT_PATH = Path(__file__).resolve().parent / "models" / "phase6_model_D_best.pth"


@st.cache_resource
def get_model():
    """Load the trained Model D checkpoint once per Streamlit server lifecycle."""
    return load_model(CHECKPOINT_PATH)


def compute_image_signature(mode: str, canvas_key: int, image: Image.Image) -> str:
    """Create a lightweight signature identifying the current input image and mode."""
    digest = hashlib.sha256(image.convert("L").tobytes()).hexdigest()
    return f"{mode}:{canvas_key}:{image.size}:{digest}"


def build_probability_chart(probabilities: list[float], predicted_digit: int):
    """Build a 10-bar Matplotlib chart of Softmax scores (%) highlighting the predicted digit."""
    digits = list(range(10))
    percentages = [p * 100.0 for p in probabilities]
    colors = ["#1f77b4" if d == predicted_digit else "#c7d2e0" for d in digits]

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    bars = ax.bar(digits, percentages, color=colors, edgecolor="#6c7a89", linewidth=0.6)
    ax.set_title("Softmax Score Distribution for All 10 Digits")
    ax.set_xlabel("Digit (0–9)")
    ax.set_ylabel("Softmax Score (%)")
    ax.set_xticks(digits)
    ax.set_ylim(0, 108)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    for bar, pct in zip(bars, percentages):
        if pct >= 1.0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                pct + 1.5,
                f"{pct:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    return fig


def get_top_k_predictions(probabilities: list[float], k: int = 3) -> list[tuple[int, float]]:
    """Return top-k (digit, score_percent) tuples sorted in descending order."""
    indexed = [(digit, prob * 100.0) for digit, prob in enumerate(probabilities)]
    indexed.sort(key=lambda item: item[1], reverse=True)
    return indexed[:k]


st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="✍️",
    layout="centered",
)

# Header
st.title("Handwritten Digit Recognition")
st.caption("AI-powered MNIST digit classifier")
st.divider()

# Load cached model with error handling
try:
    model = get_model()
except Exception as exc:
    st.error(f"Failed to load trained Model D checkpoint ({CHECKPOINT_PATH}): {exc}")
    st.stop()

if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0
if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

# Input mode selector (only one input mode active at a time)
input_mode = st.radio(
    "Choose an input method:",
    options=["Draw a Digit", "Upload an Image"],
    horizontal=True,
)

input_image = None

if input_mode == "Draw a Digit":
    st.subheader("Draw a Digit (0–9)")
    st.info("Draw **one digit at a time** cleanly in the center of the canvas.")

    col_canvas, col_controls = st.columns([2, 1])
    with col_controls:
        stroke_width = st.slider("Brush size", min_value=8, max_value=32, value=18)
        if st.button("Clear Canvas", use_container_width=True):
            st.session_state.canvas_key += 1
            st.session_state.prediction_result = None
            st.rerun()

    with col_canvas:
        canvas_result = st_canvas(
            fill_color="rgba(255, 255, 255, 0)",
            stroke_width=stroke_width,
            stroke_color="#000000",
            background_color="#FFFFFF",
            height=280,
            width=280,
            drawing_mode="freedraw",
            return_image_data=True,
            key=f"digit_canvas_{st.session_state.canvas_key}",
        )

    if canvas_result.image_data is not None:
        if (canvas_result.image_data[:, :, :3] < 250).any():
            input_image = Image.fromarray(canvas_result.image_data.astype("uint8"), mode="RGBA").convert("RGB")
            with col_controls:
                st.image(input_image, caption="Current Drawing", width=140)

else:
    st.subheader("Upload a Digit Image")
    uploaded_file = st.file_uploader(
        "Upload a PNG or JPG image of a single handwritten digit (0–9):",
        type=["png", "jpg", "jpeg"],
    )

    if uploaded_file is not None:
        try:
            uploaded_img = Image.open(uploaded_file)
            uploaded_img.load()
            input_image = uploaded_img
            st.image(uploaded_img, caption=f"Uploaded: {uploaded_file.name}", width=220)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            st.session_state.prediction_result = None
            st.error(f"Invalid image file: {exc}")

# Invalidate stale prediction if input changed, was cleared, or user switched mode
current_signature = (
    compute_image_signature(input_mode, st.session_state.canvas_key, input_image)
    if input_image is not None
    else None
)
if (
    st.session_state.prediction_result is not None
    and st.session_state.prediction_result["signature"] != current_signature
):
    st.session_state.prediction_result = None

st.divider()

# Prediction section connected to cached Model D
st.subheader("Prediction")
if st.button("Predict", type="primary", use_container_width=True):
    if input_image is None:
        st.session_state.prediction_result = None
        st.warning("Please draw a digit or upload a valid image first.")
    else:
        try:
            image_tensor = preprocess_image(input_image)
            if not torch.isfinite(image_tensor).all():
                st.session_state.prediction_result = None
                st.error("Preprocessed image contains invalid (NaN or infinite) values.")
            elif float(image_tensor.max().item()) <= 0.0:
                st.session_state.prediction_result = None
                st.warning("No digit stroke was detected. Please draw or upload a clearer digit.")
            else:
                # predict_digit() already applies Softmax — do not apply it again
                predicted_digit, confidence, probs = predict_digit(model, image_tensor)
                st.session_state.prediction_result = {
                    "signature": current_signature,
                    "predicted_digit": predicted_digit,
                    "confidence": confidence,
                    "probabilities": probs,
                    "preprocessed": image_tensor.squeeze(0).squeeze(0).numpy(),
                }
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            st.session_state.prediction_result = None
            st.error(f"Prediction failed: {exc}")

# Render prediction visualization only when a valid result matches the active input
result = st.session_state.prediction_result
if result is not None:
    pred_digit = result["predicted_digit"]
    conf_pct = result["confidence"] * 100.0
    probs = result["probabilities"]

    # 1. Predicted Digit & Confidence-like Score
    col_pred, col_conf = st.columns(2)
    with col_pred:
        st.metric("Predicted Digit", str(pred_digit))
    with col_conf:
        st.metric("Confidence-like Score", f"{conf_pct:.2f}%")
    st.caption(
        "Scores are raw Softmax outputs for relative comparison — not calibrated probabilities or a guarantee of correctness."
    )

    # 2. Top 3 Predictions
    st.markdown("#### Top 3 Predictions")
    rank_labels = ["First", "Second", "Third"]
    top3 = get_top_k_predictions(probs, k=3)
    for label, (digit, score_pct) in zip(rank_labels, top3):
        st.write(f"- **{label}:** digit **{digit}** — `{score_pct:.2f}%`")

    # 3. Probability Distribution for All 10 Digits
    st.markdown("#### Probability Distribution for All 10 Digits")
    fig = build_probability_chart(probs, pred_digit)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # 4. Preprocessed Image Preview
    with st.expander("Preprocessed Image Preview (28×28)"):
        st.image(
            result["preprocessed"],
            caption="Preprocessed 28×28 Tensor",
            width=140,
            clamp=True,
        )
