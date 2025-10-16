import os
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
from PIL import Image
import torch
import numpy as np

from models import load_model, INPUT_SIZE

# -------- Config --------
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tif", "tiff"}
MAX_CONTENT_LENGTH = 8 * 1024 * 1024  # 8MB
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(os.path.dirname(__file__),"brain_tumor_pytorch_v3_kfold.pth"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app = Flask(__name__)
app.secret_key = "replace-this-with-a-random-secret"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# Lazy model load on first request for faster startup if desired
_model = None
def get_model():
    global _model
    if _model is None:
        if not os.path.isfile(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}. "
                                    f"Place 'brain_tumor_pytorch_v3_kfold.pth' next to app.py or set MODEL_PATH env.")
        _model = load_model(MODEL_PATH, device=DEVICE)
    return _model

def allowed_file(filename:str)->bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(img: Image.Image) -> torch.Tensor:
    # Convert to RGB, resize to training size, normalize to [0,1], CHW tensor
    img = img.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
    tensor = torch.from_numpy(arr).unsqueeze(0)  # add batch
    return tensor

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        flash("No file part in the request."); return redirect(url_for("index"))
    file = request.files["image"]
    if file.filename == "":
        flash("No file selected."); return redirect(url_for("index"))
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        save_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{filename}"
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], save_name)
        file.save(save_path)

        try:
            img = Image.open(save_path)
        except Exception as e:
            flash(f"Cannot open image: {e}")
            return redirect(url_for("index"))

        x = preprocess_image(img).to(DEVICE)
        model = get_model()
        with torch.no_grad():
            prob = model(x).squeeze().item()
        label = "Tumor" if prob >= 0.5 else "No Tumor"
        conf = prob if label == "Tumor" else (1.0 - prob)
        conf_pct = round(conf * 100.0, 2)

        return render_template("result.html",
                               image_path=os.path.join("uploads", save_name),
                               label=label,
                               prob=round(prob, 4),
                               conf_pct=conf_pct,
                               device=DEVICE)
    else:
        flash("Invalid file type. Allowed: png, jpg, jpeg, bmp, tif, tiff")
        return redirect(url_for("index"))

if __name__ == "__main__":
    # For local testing: python app.py
    app.run(host="0.0.0.0", port=5000, debug=True)


# python -m venv venv
# venv\Scripts\activate
# pip install -r requirements.txt
