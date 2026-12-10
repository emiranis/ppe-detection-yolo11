# Helper functions for the Streamlit app (kept in a separate file so they can be tested in the notebook)
import time
import numpy as np

PERSON_CONF = 0.50  # a worker must be detected with at least this confidence
PPE_CONF = 0.50     # a helmet or a safety vest must be detected with at least this confidence
PPE_ITEMS = ["helmet", "vest"]  # the two most reliable PPE classes of the model (test mAP@0.5 0.87 and 0.91)


def check_image_content(image):
    """Reject very small or empty (one colour) images before running the model."""
    w, h = image.size
    if w < 64 or h < 64:
        return False, "The image is too small (minimum 64 x 64 pixels)."
    if np.asarray(image).std() < 5:
        return False, "The image is empty (it has only one colour)."
    return True, ""


def detect(model, image, conf=0.35):
    """Run YOLO on one image. Returns the result, labels, scores and the inference time in ms."""
    start = time.time()
    result = model.predict(image, conf=conf, verbose=False)[0]
    ms = (time.time() - start) * 1000
    labels = [model.names[int(c)] for c in result.boxes.cls]
    scores = [float(s) for s in result.boxes.conf]
    return result, labels, scores, ms


def is_construction_photo(labels, scores):
    """Simple rule: a valid photo must show a worker AND a helmet or a safety vest."""
    has_worker = any(l == "Person" and s >= PERSON_CONF for l, s in zip(labels, scores))
    has_ppe = any(l in PPE_ITEMS and s >= PPE_CONF for l, s in zip(labels, scores))
    if not has_worker:
        return False, "No construction worker was found in this image."
    if not has_ppe:
        return False, "A person was found, but no helmet or safety vest."
    return True, ""
