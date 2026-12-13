import io
import json
import logging
import os
from pathlib import Path
from secrets import choice as random_choice
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, request, send_file, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError
from waitress import serve

ROOT = Path(__file__).resolve().parent
NAMES = {
    "ResNet18": "ResNet-18",
    "CustomCNN": "Custom CNN",
    "CustomCNN_Retrain": "Custom CNN · Repeat",
    "LightweightCNN": "Lightweight CNN",
}
LIMIT = 10 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 20_000_000
app = Flask(__name__, static_folder=str(ROOT / "web"), static_url_path="/assets")
app.config["MAX_CONTENT_LENGTH"] = LIMIT


def bundled_file(path):
    if path.is_file():
        return str(path)
    parts = sorted(path.parent.glob(f"{path.name}.[0-9][0-9][0-9]"))
    if not parts or any(part.suffix != f".{index:03d}" for index, part in enumerate(parts)):
        raise FileNotFoundError(f"Missing files for {path.name}")
    return b"".join(part.read_bytes() for part in parts)


test_archive = None
test_images = []
try:
    archive = bundled_file(ROOT / "models" / "test-images.zip")
    test_archive = ZipFile(io.BytesIO(archive) if isinstance(archive, bytes) else archive)
    test_images = json.loads(test_archive.read("manifest.json"))
except FileNotFoundError:
    logging.info("The optional held-out image bundle is unavailable.")

models = {}
options = ort.SessionOptions()
options.intra_op_num_threads = 2
for key, name in NAMES.items():
    try:
        folder = ROOT / "models"
        meta = json.loads((folder / f"{key}.json").read_text(encoding="utf-8"))
        model_data = bundled_file(folder / f"{key}.onnx")
        session = ort.InferenceSession(model_data, options,
                                       providers=["CPUExecutionProvider"])
        models[key] = (meta, session)
    except Exception:
        logging.exception("Unable to load model %s", key)


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/models")
def catalog():
    return jsonify([
        dict(id=key, name=name, ready=key in models, **(models[key][0] if key in models else {}))
        for key, name in NAMES.items()
    ])


@app.get("/api/test-image")
def random_test_image():
    if not test_images:
        return jsonify(error="The test image collection is unavailable."), 503
    exclude = request.args.get("exclude", type=int)
    ids = [index for index in range(len(test_images)) if index != exclude]
    image_id = random_choice(ids or range(len(test_images)))
    payload = jsonify(id=image_id, label=test_images[image_id]["label"],
                      url=f"/api/test-image/{image_id}")
    payload.headers["Cache-Control"] = "no-store"
    return payload


@app.get("/api/test-image/<int:image_id>")
def test_image(image_id):
    if image_id >= len(test_images):
        return jsonify(error="Test image not found."), 404
    name = test_images[image_id]["name"]
    return send_file(io.BytesIO(test_archive.read(name)), download_name=name)


@app.get("/health")
def health():
    ready = len(models) == len(NAMES)
    return jsonify(ready=ready, loaded=len(models)), 200 if ready else 503


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="Choose an image smaller than 10 MB."), 413


@app.post("/api/classify")
def classify():
    choice = request.args.get("model", "all")
    keys = list(NAMES) if choice == "all" else [choice]
    if any(key not in NAMES for key in keys):
        return jsonify(error="Unknown model."), 400
    if any(key not in models for key in keys):
        return jsonify(error="One or more selected models are offline."), 503
    try:
        with Image.open(io.BytesIO(request.get_data()), formats=("JPEG", "PNG", "BMP")) as source:
            if source.width * source.height > Image.MAX_IMAGE_PIXELS:
                return jsonify(error="Choose an image with at most 20 million pixels."), 400
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        return jsonify(error="Choose a readable JPEG, PNG, or BMP image."), 400

    predictions = []
    tensors = {}
    for key in keys:
        meta, session = models[key]
        height, width, _ = meta["size"]
        if (height, width) not in tensors:
            resized = image.resize((width, height), Image.Resampling.BICUBIC)
            tensors[height, width] = np.ascontiguousarray(
                np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)[None]
            )
        start = perf_counter()
        probabilities = session.run(None, {"pixels": tensors[height, width]})[0].reshape(-1)
        elapsed = (perf_counter() - start) * 1000
        if (len(probabilities) != len(meta["labels"]) or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1, atol=1e-4)):
            return jsonify(error=f"{NAMES[key]} returned invalid scores."), 500
        scores = sorted(
            ({"label": label, "score": float(score)} for label, score in zip(meta["labels"], probabilities)),
            key=lambda item: item["score"], reverse=True
        )
        predictions.append(dict(id=key, name=NAMES[key], elapsed_ms=elapsed, scores=scores))
    return jsonify(predictions=predictions)


if __name__ == "__main__":
    serve(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")),
          threads=4, max_request_body_size=LIMIT)
