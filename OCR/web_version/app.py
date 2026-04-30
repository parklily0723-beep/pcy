"""
Web application for handwritten digit recognition.
Flask-based server with HTML/JS frontend.
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from flask import Flask, render_template, request, jsonify


app = Flask(__name__)


class CNN(nn.Module):
    """CNN model for digit recognition."""

    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = x.view(-1, 128 * 3 * 3)
        x = self.dropout(torch.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


class DigitRecognizer:
    """Digit recognition inference class."""

    def __init__(self, model_path="model/mnist_cnn_model.pth"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CNN().to(self.device)
        self.model_path = model_path

        self.transform = transforms.Compose(
            [
                transforms.Grayscale(),
                transforms.Resize((28, 28)),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        )

        self.load_model()

    def load_model(self):
        """Load trained model."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model not found: {self.model_path}\n"
                f"Please run 'python train.py' first to train the model."
            )

        self.model.load_state_dict(torch.load(self.model_path, weights_only=True))
        self.model.eval()
        print(f"Model loaded from: {self.model_path}")

    def predict_from_image_data(self, image_data):
        """Predict digit from base64 image data."""
        import base64
        import io

        header, encoded = image_data.split(",", 1)
        data = base64.b64decode(encoded)
        image = Image.open(io.BytesIO(data)).convert("L")
        image = Image.eval(image, lambda x: 255 - x)
        return self._predict_image(image)

    def _predict_image(self, image):
        """Internal prediction method."""
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(img_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        probs = probabilities.cpu().numpy()[0]
        return predicted.item(), confidence.item(), probs.tolist()


recognizer = DigitRecognizer(model_path="model/mnist_cnn_model.pth")


@app.route("/")
def index():
    """Render the main page."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Handle prediction requests."""
    try:
        data = request.get_json()
        image_data = data.get("image")

        if not image_data:
            return jsonify({"error": "No image data provided"}), 400

        digit, confidence, probabilities = recognizer.predict_from_image_data(
            image_data
        )

        return jsonify(
            {
                "digit": digit,
                "confidence": confidence,
                "probabilities": probabilities,
            }
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("=" * 50)
    print("Digit Recognition - Web Version")
    print("=" * 50)
    print(f"Using device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print("Open http://localhost:5000 in your browser")
    print("=" * 50)

    app.run(debug=True, host="0.0.0.0", port=5000)
