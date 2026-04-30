"""
Terminal-based Handwritten Digit Recognition
Draw digits using mouse/touchpad and see predictions in terminal.
Uses a simple click-to-draw canvas in terminal.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageDraw
import numpy as np

os.environ["SDL_VIDEODRIVER"] = "dummy"

import pygame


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
    """Digit recognition class."""

    def __init__(self, model_path="mnist_cnn_model.pth"):
        self.device = torch.device("cpu")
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
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        self.model.load_state_dict(torch.load(self.model_path, weights_only=True))
        self.model.eval()
        print(f"Model loaded: {self.model_path}")

    def predict(self, image):
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.model(img_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        return predicted.item(), confidence.item(), probabilities.cpu().numpy()[0]


class TerminalDrawingApp:
    """Terminal-based drawing and prediction app."""

    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Draw Digit - Terminal Mode")

        self.CANVAS_SIZE = 280
        self.WINDOW_SIZE = self.CANVAS_SIZE + 100

        self.screen = pygame.display.set_mode((self.CANVAS_SIZE, self.WINDOW_SIZE))
        self.clock = pygame.time.Clock()

        self.canvas = pygame.Surface((self.CANVAS_SIZE, self.CANVAS_SIZE))
        self.canvas.fill((255, 255, 255))

        self.font = pygame.font.Font(None, 28)
        self.font_small = pygame.font.Font(None, 20)

        self.drawing = False
        self.last_pos = None
        self.has_drawn = False
        self.result = None

        self.recognizer = DigitRecognizer()

    def run(self):
        print("\n" + "=" * 50)
        print("TERMINAL DIGIT RECOGNITION")
        print("=" * 50)
        print("Draw a digit with your mouse!")
        print("- Left click & drag: Draw")
        print("- Right click: Predict")
        print("- ESC: Clear")
        print("- Q: Quit")
        print("=" * 50 + "\n")

        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.canvas.fill((255, 255, 255))
                        self.has_drawn = False
                        self.result = None
                    elif event.key == pygame.K_q:
                        running = False
                    elif event.key == pygame.K_RETURN:
                        if self.has_drawn:
                            self.predict()

                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        self.drawing = True
                        self.last_pos = event.pos
                        if (
                            0 <= event.pos[0] < self.CANVAS_SIZE
                            and 0 <= event.pos[1] < self.CANVAS_SIZE
                        ):
                            self.has_drawn = True
                            pygame.draw.circle(self.canvas, (0, 0, 0), event.pos, 10)
                    elif event.button == 3:
                        if self.has_drawn:
                            self.predict()

                elif event.type == pygame.MOUSEMOTION:
                    if self.drawing and self.last_pos:
                        if (
                            0 <= event.pos[0] < self.CANVAS_SIZE
                            and 0 <= event.pos[1] < self.CANVAS_SIZE
                        ):
                            pygame.draw.line(
                                self.canvas, (0, 0, 0), self.last_pos, event.pos, 20
                            )
                            self.last_pos = event.pos

                elif event.type == pygame.MOUSEBUTTONUP:
                    self.drawing = False
                    self.last_pos = None

            self.screen.fill((40, 40, 40))
            self.screen.blit(self.canvas, (0, 40))
            pygame.draw.rect(
                self.screen,
                (100, 100, 100),
                (0, 40, self.CANVAS_SIZE, self.CANVAS_SIZE),
                2,
            )

            title = self.font.render(
                "Draw: 0-9 | Right-click: Predict | ESC: Clear | Q: Quit",
                True,
                (200, 200, 200),
            )
            self.screen.blit(
                title, (self.CANVAS_SIZE // 2 - title.get_width() // 2, 10)
            )

            if self.result:
                result_text = self.font.render(
                    f"Prediction: {self.result[0]} | Confidence: {self.result[1] * 100:.1f}%",
                    True,
                    (100, 255, 100),
                )
                self.screen.blit(
                    result_text,
                    (
                        self.CANVAS_SIZE // 2 - result_text.get_width() // 2,
                        self.WINDOW_SIZE - 30,
                    ),
                )

            pygame.display.flip()
            self.clock.tick(60)

        pygame.quit()

    def predict(self):
        img_str = pygame.image.tostring(self.canvas, "RGB")
        img = Image.frombytes(
            "RGB", (self.CANVAS_SIZE, self.CANVAS_SIZE), img_str
        ).convert("L")
        inverted = Image.eval(img, lambda x: 255 - x)

        digit, confidence, probs = self.recognizer.predict(inverted)
        self.result = (digit, confidence)

        print(f"\n>>> PREDICTION: {digit} (Confidence: {confidence * 100:.1f}%)\n")
        print("Probabilities:")
        for i, p in enumerate(probs):
            bar = "█" * int(p * 20)
            print(f"  {i}: {p * 100:5.1f}% |{bar}")
        print()


def main():
    app = TerminalDrawingApp()
    app.run()


if __name__ == "__main__":
    main()
