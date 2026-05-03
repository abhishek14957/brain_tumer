from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np
from PIL import Image
from flask_cors import CORS
import os
import boto3

app = Flask(__name__)
CORS(app)

# =====================================================
# MODEL SETTINGS
# =====================================================

MODEL_PATH = "brain_tumor_model.keras"

# Your S3 bucket details
BUCKET_NAME = "abhishekbraintumerml"
MODEL_KEY = "brain_tumor_model.keras"

# =====================================================
# DOWNLOAD MODEL FROM S3 USING BOTO3 (PRIVATE BUCKET SAFE)
# =====================================================

if not os.path.exists(MODEL_PATH):
    print("Downloading model from S3 using boto3...")

    try:
        s3 = boto3.client("s3")

        s3.download_file(
            BUCKET_NAME,
            MODEL_KEY,
            MODEL_PATH
        )

        print("Model downloaded successfully!")

    except Exception as e:
        raise Exception(f"Failed to download model from S3: {str(e)}")

# =====================================================
# LOAD MODEL
# =====================================================

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

# =====================================================
# CLASS LABELS
# =====================================================

classes = [
    "Mild",
    "Moderate",
    "No Tumor",
    "Very Mild"
]

# =====================================================
# IMAGE PREPROCESSING
# =====================================================

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((224, 224))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# =====================================================
# HOME ROUTE
# =====================================================

@app.route("/")
def home():
    return render_template("index.html")

# =====================================================
# API HEALTH CHECK
# =====================================================

@app.route("/api")
def api():
    return jsonify({
        "message": "Brain Tumor Detection API Running Successfully"
    })

# =====================================================
# PREDICTION ROUTE
# =====================================================

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "file" not in request.files:
            return jsonify({
                "error": "No file uploaded"
            }), 400

        file = request.files["file"]

        if file.filename == "":
            return jsonify({
                "error": "Empty filename"
            }), 400

        # Open and preprocess image
        image = Image.open(file)
        img = preprocess_image(image)

        # Predict
        prediction = model.predict(img)

        class_index = int(np.argmax(prediction))
        result = classes[class_index]
        confidence = float(np.max(prediction))

        return jsonify({
            "prediction": result,
            "confidence": round(confidence, 4)
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500

# =====================================================
# RUN APP
# =====================================================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )