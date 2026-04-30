"""
Handwritten Digit Recognition GUI Application
A standalone GUI for drawing and recognizing handwritten digits.
"""

import os
import sys

os.environ["SDL_VIDEODRIVER"] = "dummy"

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
from PIL import Image
import pygame

pygame.init()

WINDOW_WIDTH = 400
WINDOW_HEIGHT = 500
CANVAS_SIZE = 280
BRUSH_SIZE = 20

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (128, 128, 128)
DARK_GRAY = (50, 50, 50)
LIGHT_GRAY = (220, 220, 220)
BLUE = (70, 130, 180)
GREEN = (60, 179, 113)
RED = (220, 20, 60)


class CNN(nn.Module):
    """CNN model for digit recognition."""

    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(-1, 128 * 3 * 3)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


class DigitRecognizerApp:
    """Main application class for digit recognition GUI."""

    def __init__(self):
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Handwritten Digit Recognition")
        self.clock = pygame.time.Clock()
        self.font_large = pygame.font.Font(None, 72)
        self.font_medium = pygame.font.Font(None, 36)
        self.font_small = pygame.font.Font(None, 24)

        self.canvas = pygame.Surface((CANVAS_SIZE, CANVAS_SIZE))
        self.canvas.fill(WHITE)
        self.drawing = False
        self.last_pos = None
        self.has_drawn = False

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CNN().to(self.device)
        self.model_path = "mnist_cnn_improved.pth"

        self.transform = transforms.Compose(
            [
                transforms.Grayscale(),
                transforms.Resize((28, 28)),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        )

        self.prediction = None
        self.confidence = 0.0
        self.is_training = False
        self.training_progress = 0
        self.test_accuracy = 0.0

        self.load_or_train_model()

    def load_or_train_model(self):
        """Load existing model or train a new one."""
        if os.path.exists(self.model_path):
            self.model.load_state_dict(torch.load(self.model_path, weights_only=True))
            self.model.eval()
            print(f"Model loaded from {self.model_path}")
            self.test_model()
        else:
            self.train_model()

    def train_model(self):
        """Train the CNN model on MNIST dataset."""
        self.is_training = True
        print("Training new model...")

        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
        )

        train_dataset = datasets.MNIST(
            root="./data", train=True, download=True, transform=transform
        )
        test_dataset = datasets.MNIST(
            root="./data", train=False, download=True, transform=transform
        )

        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

        epochs = 10
        for epoch in range(epochs):
            self.model.train()
            self.training_progress = (epoch + 1) / epochs
            correct = 0
            total = 0

            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(data)
                loss = criterion(outputs, target)
                loss.backward()
                optimizer.step()

                _, predicted = torch.max(outputs.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()

            scheduler.step()
            self.test_accuracy = self.evaluate_model(test_loader)
            print(
                f"Epoch {epoch + 1}/{epochs} - Test Accuracy: {self.test_accuracy:.2f}%"
            )

        torch.save(self.model.state_dict(), self.model_path)
        print(f"Model saved to {self.model_path}")
        self.is_training = False

    def evaluate_model(self, test_loader):
        """Evaluate model accuracy."""
        self.model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                outputs = self.model(data)
                _, predicted = torch.max(outputs.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()

        return 100 * correct / total

    def test_model(self):
        """Quick test on MNIST samples."""
        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
        )
        test_dataset = datasets.MNIST(
            root="./data", train=False, download=True, transform=transform
        )
        test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
        self.test_accuracy = self.evaluate_model(test_loader)
        print(f"Model Test Accuracy: {self.test_accuracy:.2f}%")

    def predict_digit(self):
        """Predict digit from canvas."""
        img_str = pygame.image.tostring(self.canvas, "RGB")
        img = Image.frombytes("RGB", (CANVAS_SIZE, CANVAS_SIZE), img_str).convert("L")
        inverted = Image.eval(img, lambda x: 255 - x)
        img_tensor = self.transform(inverted).unsqueeze(0).to(self.device)

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(img_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        self.prediction = predicted.item()
        self.confidence = confidence.item() * 100

    def clear_canvas(self):
        """Clear the drawing canvas."""
        self.canvas.fill(WHITE)
        self.has_drawn = False
        self.prediction = None
        self.confidence = 0.0

    def draw_button(self, rect, text, color, hover=False):
        """Draw a button with text."""
        if hover:
            color = tuple(min(c + 30, 255) for c in color)
        pygame.draw.rect(self.screen, color, rect, border_radius=10)
        text_surf = self.font_small.render(text, True, WHITE)
        text_rect = text_surf.get_rect(center=rect.center)
        self.screen.blit(text_surf, text_rect)
        return rect

    def run(self):
        """Main application loop."""
        running = True

        predict_btn = pygame.Rect(20, 320, 170, 50)
        clear_btn = pygame.Rect(210, 320, 170, 50)

        predict_hover = False
        clear_hover = False

        while running:
            mouse_pos = pygame.mouse.get_pos()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.clear_canvas()
                    elif event.key == pygame.K_RETURN or event.key == pygame.K_SPACE:
                        if self.has_drawn:
                            self.predict_digit()

                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        if predict_btn.collidepoint(mouse_pos) and self.has_drawn:
                            self.predict_digit()
                        elif clear_btn.collidepoint(mouse_pos):
                            self.clear_canvas()
                        else:
                            self.drawing = True
                            self.last_pos = event.pos
                            if self.is_within_canvas(event.pos):
                                self.has_drawn = True
                                pygame.draw.circle(
                                    self.canvas, BLACK, event.pos, BRUSH_SIZE // 2
                                )

                elif event.type == pygame.MOUSEMOTION:
                    if self.drawing and self.last_pos:
                        if self.is_within_canvas(event.pos):
                            pygame.draw.line(
                                self.canvas, BLACK, self.last_pos, event.pos, BRUSH_SIZE
                            )
                            self.last_pos = event.pos

                elif event.type == pygame.MOUSEBUTTONUP:
                    self.drawing = False
                    self.last_pos = None

            predict_hover = predict_btn.collidepoint(mouse_pos)
            clear_hover = clear_btn.collidepoint(mouse_pos)

            self.screen.fill(DARK_GRAY)

            canvas_rect = pygame.Rect(
                (WINDOW_WIDTH - CANVAS_SIZE) // 2, 20, CANVAS_SIZE, CANVAS_SIZE
            )
            pygame.draw.rect(self.screen, LIGHT_GRAY, canvas_rect)
            self.screen.blit(self.canvas, canvas_rect.topleft)
            pygame.draw.rect(self.screen, GRAY, canvas_rect, 3)

            title = self.font_medium.render("Draw a digit (0-9)", True, WHITE)
            self.screen.blit(title, (WINDOW_WIDTH // 2 - title.get_width() // 2, 310))

            self.draw_button(predict_btn, "PREDICT", BLUE, predict_hover)
            self.draw_button(clear_btn, "CLEAR", RED, clear_hover)

            if self.prediction is not None:
                result_text = self.font_large.render(f"{self.prediction}", True, GREEN)
                conf_text = self.font_small.render(
                    f"Confidence: {self.confidence:.1f}%", True, WHITE
                )
                self.screen.blit(
                    result_text, (WINDOW_WIDTH // 2 - result_text.get_width() // 2, 380)
                )
                self.screen.blit(
                    conf_text, (WINDOW_WIDTH // 2 - conf_text.get_width() // 2, 460)
                )

            if self.is_training:
                train_text = self.font_medium.render("Training...", True, WHITE)
                self.screen.blit(
                    train_text, (WINDOW_WIDTH // 2 - train_text.get_width() // 2, 400)
                )

            accuracy_text = self.font_small.render(
                f"Model Accuracy: {self.test_accuracy:.1f}%", True, (180, 180, 180)
            )
            self.screen.blit(accuracy_text, (10, WINDOW_HEIGHT - 30))

            instructions = self.font_small.render(
                "ESC: Clear | SPACE/ENTER: Predict | Click: Draw", True, (150, 150, 150)
            )
            self.screen.blit(
                instructions,
                (WINDOW_WIDTH - instructions.get_width() - 10, WINDOW_HEIGHT - 30),
            )

            pygame.display.flip()
            self.clock.tick(60)

        pygame.quit()

    def is_within_canvas(self, pos):
        """Check if position is within canvas area."""
        canvas_x = (WINDOW_WIDTH - CANVAS_SIZE) // 2
        canvas_y = 20
        return (
            canvas_x <= pos[0] < canvas_x + CANVAS_SIZE
            and canvas_y <= pos[1] < canvas_y + CANVAS_SIZE
        )


def main():
    """Entry point."""
    print("=" * 50)
    print("Handwritten Digit Recognition")
    print("=" * 50)
    print(f"Using device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print("=" * 50)
    app = DigitRecognizerApp()
    app.run()


if __name__ == "__main__":
    main()
