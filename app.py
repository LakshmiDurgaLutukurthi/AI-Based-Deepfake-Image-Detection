import os
import numpy as np
import tensorflow as tf

from PIL import Image
from flask import Flask, render_template, request

app = Flask(__name__)

MODEL_PATH = "model/deepfake_detector.keras"
UPLOAD_FOLDER = "static/uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load trained AI model
model = tf.keras.models.load_model(MODEL_PATH)

IMG_SIZE = 224


def detect_deepfake(image_path):

    image = Image.open(image_path).convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))

    image_array = np.array(image)
    image_array = image_array / 255.0

    image_array = np.expand_dims(image_array, axis=0)

    prediction = model.predict(
        image_array,
        verbose=0
    )[0][0]

    # Class mapping:
    # fake = 0
    # real = 1

    if prediction >= 0.5:
        result = "REAL"
        confidence = prediction * 100
    else:
        result = "DEEPFAKE"
        confidence = (1 - prediction) * 100

    return result, confidence


@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    confidence = None
    image_path = None
    error = None

    if request.method == "POST":

        if "image" not in request.files:
            error = "Please select an image."
            return render_template(
                "index.html",
                error=error
            )

        file = request.files["image"]

        if file.filename == "":
            error = "Please select an image."
            return render_template(
                "index.html",
                error=error
            )

        allowed = [".jpg", ".jpeg", ".png", ".webp"]

        extension = os.path.splitext(
            file.filename
        )[1].lower()

        if extension not in allowed:
            error = "Invalid image format."
            return render_template(
                "index.html",
                error=error
            )

        filename = "uploaded_image" + extension

        filepath = os.path.join(
            UPLOAD_FOLDER,
            filename
        )

        file.save(filepath)

        result, confidence = detect_deepfake(filepath)

        image_path = "/" + filepath.replace("\\", "/")

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        image_path=image_path,
        error=error
    )


if __name__ == "__main__":

    print("==============================")
    print(" AI-BASED DEEPFAKE DETECTION")
    print("==============================")
    print("Server: http://127.0.0.1:5000")

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )