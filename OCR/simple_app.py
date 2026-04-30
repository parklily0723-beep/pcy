"""
Simple Terminal Digit Recognition
No GUI needed - works in any terminal!
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os

os.environ["SDL_VIDEODRIVER"] = "dummy"
import pygame


class CNN(nn.Module):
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


class SimpleRecognizer:
    def __init__(self, model_path="mnist_cnn_model.pth"):
        self.device = torch.device("cpu")
        self.model = CNN().to(self.device)
        self.transform = transforms.Compose(
            [
                transforms.Grayscale(),
                transforms.Resize((28, 28)),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        )

        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, weights_only=True))
            self.model.eval()
            print(f"Model loaded: {model_path}")
        else:
            raise FileNotFoundError(f"Model not found: {model_path}")

    def predict(self, image_path):
        img = Image.open(image_path).convert("L")
        img_tensor = self.transform(img).unsqueeze(0)

        with torch.no_grad():
            outputs = self.model(img_tensor)
            probs = F.softmax(outputs, dim=1)[0].numpy()
            pred = probs.argmax()
            conf = probs.max()

        return pred, conf, probs


def main():
    import sys

    print("=" * 50)
    print("Simple Digit Recognition")
    print("=" * 50)
    print("\nUsage: python simple_app.py [image_path]")
    print("\nExample:")
    print("  python simple_app.py test_digit.png")
    print("=" * 50)

    recognizer = SimpleRecognizer()

    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        if os.path.exists(image_path):
            pred, conf, probs = recognizer.predict(image_path)
            print(f"\n>>> Prediction: {pred}")
            print(f">>> Confidence: {conf * 100:.1f}%\n")
            print("All probabilities:")
            for i, p in enumerate(probs):
                bar = "█" * int(p * 25)
                print(f"  {i}: {p * 100:5.1f}% |{bar:<25}|")
        else:
            print(f"File not found: {image_path}")
    else:
        print("\nNo image path provided.")
        print("Place an image file and run: python simple_app.py image.png")

        test_images = [
            f for f in os.listdir(".") if f.endswith((".png", ".jpg", ".jpeg"))
        ]
        if test_images:
            print(f"\nFound images: {test_images}")
            image_path = test_images[0]
            print(f"\nTesting with: {image_path}")
            pred, conf, probs = recognizer.predict(image_path)
            print(f"\n>>> Prediction: {pred}")
            print(f">>> Confidence: {conf * 100:.1f}%\n")
            for i, p in enumerate(probs):
                bar = "█" * int(p * 25)
                print(f"  {i}: {p * 100:5.1f}% |{bar:<25}|")


if __name__ == "__main__":
    main()
