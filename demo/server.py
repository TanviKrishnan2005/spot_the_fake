# demo/server.py
#
# Local server for the live camera demo.
#
# Run:
#   pip install flask
#   python demo/server.py
#
# Then open http://localhost:5000 in your browser.
# Point your camera at a real object, then at a screen — watch the score change.

import sys
import os
import io
import base64
import tempfile

# Add the parent folder to Python path so we can import predict.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, request, jsonify, send_from_directory
from PIL import Image
from predict import predict

app = Flask(__name__)


@app.route("/")
def index():
    """Serve the demo web page."""
    demo_folder = os.path.dirname(os.path.abspath(__file__))
    return send_from_directory(demo_folder, "index.html")


@app.route("/predict", methods=["POST"])
def predict_api():
    """
    Accept a base64-encoded JPEG from the browser.
    Return a JSON object with the score.
    """
    data = request.get_json()

    if not data or "image" not in data:
        return jsonify({"error": "No image provided"}), 400

    # Decode the base64 image sent from the browser camera
    # Format: "data:image/jpeg;base64,/9j/4AAQ..."
    image_b64 = data["image"]
    if "," in image_b64:
        image_b64 = image_b64.split(",")[1]

    image_bytes = base64.b64decode(image_b64)
    pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Save to a temp file because predict() expects a file path
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        pil_image.save(tmp.name, "JPEG")
        temp_path = tmp.name

    try:
        score = predict(temp_path)
    finally:
        os.unlink(temp_path)  # clean up temp file

    return jsonify({"score": round(float(score), 2)})


if __name__ == "__main__":
    print("Starting demo server at http://localhost:5000")
    print("Press Ctrl+C to stop.")
    app.run(debug=False, host="0.0.0.0", port=5000)
