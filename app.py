import io
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

from detector import PERSON_CONF, PPE_CONF, check_image_content, detect, is_construction_photo

st.set_page_config(page_title="Construction PPE Detection", layout="wide")
st.title("Construction PPE Detection")
st.write(
    "This app uses a YOLO11n model fine-tuned on the Construction-PPE dataset. "
    "It finds workers, helmets, vests, gloves, boots, goggles, forklifts and missing PPE "
    "(no_helmet, no_vest, no_gloves, no_boots, no_goggle) in photos from construction sites."
)
with st.expander("How does the app decide if an image is valid?"):
    st.write("1. The file must be a JPG or PNG image and it must not be empty (one colour).")
    st.write(f"2. The model must find at least one worker (Person, confidence >= {PERSON_CONF}) "
             f"and a helmet or a safety vest (confidence >= {PPE_CONF}).")
    st.write("3. If not, the image is rejected and no prediction is shown, because the model "
             "was trained only on construction-site photos.")


@st.cache_resource
def load_model():
    # GitHub web upload has a size limit, so the weights are stored in two parts
    weights = Path("best.pt")
    if not weights.exists():
        parts = sorted(Path("model").glob("best.pt.part*"))
        weights.write_bytes(b"".join(p.read_bytes() for p in parts))
    return YOLO(str(weights))  # fine-tuned weights, not the original yolo11n.pt


model = load_model()
conf = st.sidebar.slider("Confidence threshold", 0.10, 0.90, 0.35, 0.05)

st.subheader("1. Click a sample image or upload your own")
samples = sorted(Path("samples").glob("*.jpg"))
if samples:
    cols = st.columns(len(samples))
    for i, (col, path) in enumerate(zip(cols, samples)):
        col.image(str(path))
        if col.button(f"Use sample {i + 1}", key=f"sample{i}"):
            st.session_state["sample"] = str(path)

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

image = None
if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("This file is not a valid image. Please upload a JPG or PNG photo.")
elif "sample" in st.session_state:
    image = Image.open(st.session_state["sample"]).convert("RGB")

if image is not None:
    st.subheader("2. Result")
    ok, message = check_image_content(image)
    if not ok:
        st.error(message + " Please upload a relevant image.")
        st.stop()

    result, labels, scores, ms = detect(model, image, conf)
    ok, message = is_construction_photo(labels, scores)

    col1, col2 = st.columns(2)
    col1.write("Original image")
    col1.image(image)

    if not ok:
        col2.error(message + " This image does not look like a construction-site photo with workers, "
                   "so the model does not make a prediction. Please upload a relevant image.")
        st.stop()

    plotted = Image.fromarray(result.plot()[:, :, ::-1])
    col2.write("Detected objects")
    col2.image(plotted)

    m1, m2 = st.columns(2)
    m1.metric("Total detected objects", len(labels))
    m2.metric("Inference time", f"{ms:.0f} ms")

    table = pd.DataFrame({"object": labels, "confidence": [round(s, 2) for s in scores]})
    counts = table["object"].value_counts().rename_axis("class").reset_index(name="count")
    c1, c2 = st.columns(2)
    c1.write("Objects per class")
    c1.dataframe(counts, hide_index=True)
    c2.write("All detections")
    c2.dataframe(table, hide_index=True)

    buf = io.BytesIO()
    plotted.save(buf, format="PNG")
    st.download_button("Download result image", buf.getvalue(),
                       file_name="detection_result.png", mime="image/png")
