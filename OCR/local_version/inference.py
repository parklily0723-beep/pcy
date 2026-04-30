"""
Inference script for handwritten digit recognition.
Local desktop version with pygame GUI.
"""

import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import pygame
import numpy as np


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

    def predict(self, image_path):
        """Predict digit from image file."""
        image = Image.open(image_path).convert("L")
        return self._predict_image(image)

    def predict_from_canvas(self, canvas_surface):
        """Predict digit from pygame surface."""
        img_str = pygame.image.tostring(canvas_surface, "RGB")
        image = Image.frombytes("RGB", canvas_surface.get_size(), img_str).convert("L")
        inverted = Image.eval(image, lambda x: 255 - x)
        return self._predict_image(inverted)

    def _predict_image(self, image):
        """Internal prediction method."""
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(img_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        probs = probabilities.cpu().numpy()[0]
        return predicted.item(), confidence.item(), probs


class DigitRecognizerGUI:
    """GUI application for digit recognition."""

    def __init__(self, recognizer):
        pygame.init()
        self.recognizer = recognizer

        self.WIDTH = 400
        self.HEIGHT = 550
        self.CANVAS_SIZE = 280
        self.BRUSH_SIZE = 18

        self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        pygame.display.set_caption("Digit Recognition")
        self.clock = pygame.time.Clock()

        self.font_large = pygame.font.Font(None, 80)
        self.font_medium = pygame.font.Font(None, 32)
        self.font_small = pygame.font.Font(None, 22)

        self.canvas = pygame.Surface((self.CANVAS_SIZE, self.CANVAS_SIZE))
        self.canvas.fill((255, 255, 255))

        self.drawing = False
        self.last_pos = None
        self.has_drawn = False
        self.prediction = None
        self.confidence = 0.0
        self.probabilities = None

    def run(self):
        """Main application loop."""
        running = True
        predict_btn = pygame.Rect(20, 320, 170, 45)
        clear_btn = pygame.Rect(210, 320, 170, 45)

        WHITE = (255, 255, 255)
        BLACK = (0, 0, 0)
        GRAY = (100, 100, 100)
        DARK_GRAY = (40, 40, 40)
        LIGHT_GRAY = (200, 200, 200)
        BLUE = (60, 120, 200)
        RED = (200, 60, 60)
        GREEN = (60, 180, 80)

        while running:
            mouse_pos = pygame.mouse.get_pos()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self._clear_canvas()
                    elif event.key in (pygame.K_SPACE, pygame.K_RETURN):
                        if self.has_drawn:
                            self._predict()
                    elif event.key == pygame.K_1:
                        self._test_mnist(1)
                    elif event.key == pygame.K_0:
                        self._test_mnist(10)

                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        if predict_btn.collidepoint(mouse_pos) and self.has_drawn:
                            self._predict()
                        elif clear_btn.collidepoint(mouse_pos):
                            self._clear_canvas()
                        else:
                            self.drawing = True
                            self.last_pos = event.pos
                            if self._in_canvas(event.pos):
                                self.has_drawn = True
                                pygame.draw.circle(
                                    self.canvas, BLACK, event.pos, self.BRUSH_SIZE // 2
                                )

                elif event.type == pygame.MOUSEMOTION:
                    if self.drawing and self.last_pos:
                        if self._in_canvas(event.pos):
                            pygame.draw.line(
                                self.canvas,
                                BLACK,
                                self.last_pos,
                                event.pos,
                                self.BRUSH_SIZE,
                            )
                            self.last_pos = event.pos

                elif event.type == pygame.MOUSEBUTTONUP:
                    self.drawing = False
                    self.last_pos = None

            predict_hover = predict_btn.collidepoint(mouse_pos)
            clear_hover = clear_btn.collidepoint(mouse_pos)

            self.screen.fill(DARK_GRAY)

            canvas_x = (self.WIDTH - self.CANVAS_SIZE) // 2
            canvas_y = 15
            pygame.draw.rect(
                self.screen,
                LIGHT_GRAY,
                (canvas_x, canvas_y, self.CANVAS_SIZE, self.CANVAS_SIZE),
            )
            self.screen.blit(self.canvas, (canvas_x, canvas_y))
            pygame.draw.rect(
                self.screen,
                GRAY,
                (canvas_x, canvas_y, self.CANVAS_SIZE, self.CANVAS_SIZE),
                3,
            )

            title = self.font_medium.render("Draw a digit (0-9)", True, WHITE)
            self.screen.blit(title, (self.WIDTH // 2 - title.get_width() // 2, 305))

            if predict_hover and self.has_drawn:
                pygame.draw.rect(
                    self.screen, (80, 150, 230), predict_btn, border_radius=8
                )
            else:
                pygame.draw.rect(self.screen, BLUE, predict_btn, border_radius=8)
            predict_text = self.font_small.render("PREDICT", True, WHITE)
            self.screen.blit(
                predict_text,
                predict_btn.center - pygame.Vector2(predict_text.get_size()) // 2,
            )

            if clear_hover:
                pygame.draw.rect(self.screen, (230, 80, 80), clear_btn, border_radius=8)
            else:
                pygame.draw.rect(self.screen, RED, clear_btn, border_radius=8)
            clear_text = self.font_small.render("CLEAR", True, WHITE)
            self.screen.blit(
                clear_text,
                clear_btn.center - pygame.Vector2(clear_text.get_size()) // 2,
            )

            if self.prediction is not None:
                result = self.font_large.render(f"{self.prediction}", True, GREEN)
                conf = self.font_small.render(
                    f"Confidence: {self.confidence:.1f}%", True, WHITE
                )
                self.screen.blit(
                    result, (self.WIDTH // 2 - result.get_width() // 2, 380)
                )
                self.screen.blit(conf, (self.WIDTH // 2 - conf.get_width() // 2, 470))

                bar_width = 300
                bar_height = 20
                bar_x = (self.WIDTH - bar_width) // 2
                bar_y = 495

                for i, prob in enumerate(self.probabilities):
                    x = bar_x + i * (bar_width // 10)
                    filled = int(bar_height * prob)
                    pygame.draw.rect(
                        self.screen, GRAY, (x, bar_y, bar_width // 10 - 2, bar_height)
                    )
                    if filled > 2:
                        color = GREEN if i == self.prediction else (150, 150, 150)
                        pygame.draw.rect(
                            self.screen,
                            color,
                            (
                                x,
                                bar_y + bar_height - filled,
                                bar_width // 10 - 2,
                                filled,
                            ),
                        )

            instructions = self.font_small.render(
                "SPACE/ENTER: Predict | ESC: Clear | T: Test 10 MNIST",
                True,
                (120, 120, 120),
            )
            self.screen.blit(
                instructions,
                (self.WIDTH // 2 - instructions.get_width() // 2, self.HEIGHT - 25),
            )

            pygame.display.flip()
            self.clock.tick(60)

        pygame.quit()

    def _in_canvas(self, pos):
        """Check if position is within canvas bounds."""
        canvas_x = (self.WIDTH - self.CANVAS_SIZE) // 2
        canvas_y = 15
        return (
            canvas_x <= pos[0] <= canvas_x + self.CANVAS_SIZE
            and canvas_y <= pos[1] <= canvas_y + self.CANVAS_SIZE
        )

    def _clear_canvas(self):
        """Clear the canvas."""
        self.canvas.fill((255, 255, 255))
        self.has_drawn = False
        self.prediction = None
        self.confidence = 0.0
        self.probabilities = None

    def _predict(self):
        """Predict the digit."""
        self.prediction, self.confidence, self.probabilities = (
            self.recognizer.predict_from_canvas(self.canvas)
        )
        self.confidence *= 100

    def _test_mnist(self, num_samples):
        """Quick test on MNIST dataset."""
        from torchvision import datasets, transforms
        from torch.utils.data import DataLoader

        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
        )
        test_dataset = datasets.MNIST(
            root="./data", train=False, download=True, transform=transform
        )
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True)

        correct = 0
        for i, (data, target) in enumerate(test_loader):
            if i >= num_samples:
                break
            data = data.to(self.recognizer.device)
            with torch.no_grad():
                outputs = self.recognizer.model(data)
                _, predicted = torch.max(outputs, 1)
                if predicted.item() == target.item():
                    correct += 1

        print(
            f"\nMNIST Test: {correct}/{num_samples} correct ({100 * correct / num_samples:.1f}%)\n"
        )


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Handwritten digit recognition inference"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="model/mnist_cnn_model.pth",
        help="Path to trained model",
    )
    parser.add_argument(
        "--image", type=str, help="Predict from image file instead of GUI"
    )

    args = parser.parse_args()

    print("=" * 50)
    print("Digit Recognition - Inference (Local Version)")
    print("=" * 50)
    print(f"Using device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print("=" * 50)

    recognizer = DigitRecognizer(model_path=args.model)

    if args.image:
        digit, confidence, probs = recognizer.predict(args.image)
        print(f"\nPredicted: {digit}")
        print(f"Confidence: {confidence * 100:.1f}%")
        print("\nProbabilities:")
        for i, p in enumerate(probs):
            bar = "#" * int(p * 30)
            print(f"  {i}: {p * 100:5.1f}% {bar}")
    else:
        print("\nStarting GUI...")
        print("Controls:")
        print("  - Draw with mouse")
        print("  - SPACE/ENTER: Predict")
        print("  - ESC: Clear")
        print("  - 1/0: Test on 1/10 MNIST samples")
        print("=" * 50)

        gui = DigitRecognizerGUI(recognizer)
        gui.run()


if __name__ == "__main__":
    main()
