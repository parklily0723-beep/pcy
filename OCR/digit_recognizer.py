"""
Handwritten Digit Recognition using Convolutional Neural Network (CNN)
This script trains a CNN model on the MNIST dataset and provides an interactive
interface for drawing digits and getting predictions.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
from PIL import Image, ImageDraw
import os
import pygame


class CNN(nn.Module):
    """
    Convolutional Neural Network for handwritten digit recognition.
    Architecture: Conv -> Pool -> Conv -> Conv -> FC -> FC
    """

    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, 10)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 128 * 3 * 3)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


class DigitRecognizer:
    """
    Handwritten digit recognition system using CNN trained on MNIST dataset.
    """

    def __init__(self, model_path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CNN().to(self.device)
        self.model_path = model_path or "mnist_cnn.pth"
        self.transform = transforms.Compose(
            [
                transforms.Grayscale(),
                transforms.Resize((28, 28)),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        )

    def train(self, epochs=5, batch_size=64, learning_rate=0.001):
        """
        Train the CNN model on MNIST dataset.

        Args:
            epochs: Number of training epochs
            batch_size: Batch size for training
            learning_rate: Learning rate for optimizer
        """
        print(f"Using device: {self.device}")

        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
        )

        print("Downloading MNIST dataset...")
        train_dataset = datasets.MNIST(
            root="./data", train=True, download=True, transform=transform
        )
        test_dataset = datasets.MNIST(
            root="./data", train=False, download=True, transform=transform
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        print(f"Training for {epochs} epochs...")
        for epoch in range(epochs):
            self.model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(data)
                loss = criterion(outputs, target)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()

                if (batch_idx + 1) % 100 == 0:
                    print(
                        f"Epoch [{epoch + 1}/{epochs}] "
                        f"Step [{batch_idx + 1}/{len(train_loader)}] "
                        f"Loss: {loss.item():.4f}"
                    )

            train_accuracy = 100 * correct / total
            test_accuracy = self.evaluate(test_loader)
            print(
                f"Epoch [{epoch + 1}/{epochs}] "
                f"Train Accuracy: {train_accuracy:.2f}% "
                f"Test Accuracy: {test_accuracy:.2f}%"
            )

        torch.save(self.model.state_dict(), self.model_path)
        print(f"Model saved to {self.model_path}")

    def evaluate(self, test_loader):
        """
        Evaluate model on test dataset.

        Args:
            test_loader: DataLoader for test data

        Returns:
            Test accuracy percentage
        """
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

    def load_model(self):
        """
        Load trained model from file.
        """
        if os.path.exists(self.model_path):
            self.model.load_state_dict(torch.load(self.model_path, weights_only=True))
            self.model.eval()
            print(f"Model loaded from {self.model_path}")
            return True
        return False

    def predict(self, image_path):
        """
        Predict digit from an image file.

        Args:
            image_path: Path to the image file

        Returns:
            Predicted digit and confidence scores
        """
        image = Image.open(image_path).convert("L")
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        return predicted.item(), confidence.item(), probabilities.cpu().numpy()[0]

    def predict_from_array(self, image_array):
        """
        Predict digit from a numpy array.

        Args:
            image_array: Numpy array of shape (28, 28) with values 0-255

        Returns:
            Predicted digit and confidence
        """
        image = Image.fromarray(image_array.astype("uint8"), mode="L")
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        return predicted.item(), confidence.item()

    def draw_and_predict(self):
        """
        Create an interactive drawing canvas using pygame for digit input.
        Returns prediction when the canvas is closed.
        """
        pygame.init()
        screen = pygame.display.set_mode((280, 320))
        pygame.display.set_caption(
            "Draw a digit - SPACE to predict, ESC to clear, Q to quit"
        )
        clock = pygame.time.Clock()
        font = pygame.font.Font(None, 24)

        canvas = pygame.Surface((280, 280))
        canvas.fill((255, 255, 255))
        pygame.draw.rect(canvas, (200, 200, 200), (0, 0, 280, 280), 2)

        drawing = False
        last_pos = None
        drawn = False

        print("Draw a digit on the canvas.")
        print("  - Left mouse button: Draw")
        print("  - SPACE: Predict")
        print("  - ESC: Clear canvas")
        print("  - Q: Quit without predicting")

        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_q:
                        running = False
                    elif event.key == pygame.K_ESCAPE:
                        canvas.fill((255, 255, 255))
                        pygame.draw.rect(canvas, (200, 200, 200), (0, 0, 280, 280), 2)
                        drawn = False
                    elif event.key == pygame.K_SPACE and drawn:
                        running = False

                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        drawing = True
                        last_pos = event.pos
                        if 0 <= event.pos[0] < 280 and 0 <= event.pos[1] < 280:
                            drawn = True
                            pygame.draw.circle(canvas, (0, 0, 0), event.pos, 8)

                elif event.type == pygame.MOUSEMOTION:
                    if drawing and last_pos:
                        if 0 <= event.pos[0] < 280 and 0 <= event.pos[1] < 280:
                            drawn = True
                            pygame.draw.line(canvas, (0, 0, 0), last_pos, event.pos, 15)
                            last_pos = event.pos

                elif event.type == pygame.MOUSEBUTTONUP:
                    drawing = False
                    last_pos = None

            screen.fill((50, 50, 50))
            screen.blit(canvas, (0, 20))

            instructions = font.render(
                "Draw a digit | SPACE: Predict | ESC: Clear | Q: Quit",
                True,
                (200, 200, 200),
            )
            screen.blit(instructions, (10, 2))

            pygame.display.flip()
            clock.tick(60)

        pygame.quit()

        if drawn:
            img_str = pygame.image.tostring(canvas, "RGB")
            img = Image.frombytes("RGB", (280, 280), img_str).convert("L")
            resized = img.resize((28, 28), Image.LANCZOS)
            img_array = np.array(resized)
            digit, confidence = self.predict_from_array(img_array)
            return digit, confidence

        return None, None


def main():
    """
    Main function to run the digit recognition system.
    """
    recognizer = DigitRecognizer()

    if not recognizer.load_model():
        print("No trained model found. Training new model...")
        recognizer.train(epochs=3)

    print("\n" + "=" * 50)
    print("Handwritten Digit Recognition")
    print("=" * 50)
    print("\nOptions:")
    print("1. Draw a digit (interactive)")
    print("2. Test on MNIST dataset")
    print("3. Train with more epochs")
    print("4. Predict from image file")
    print("q. Quit")
    print("=" * 50)

    while True:
        choice = input("\nEnter choice (1/2/3/q): ").strip()

        if choice == "1":
            digit, confidence = recognizer.draw_and_predict()
            if digit is not None:
                print(f"\nPredicted digit: {digit}")
                print(f"Confidence: {confidence * 100:.2f}%")
            else:
                print("\nNo digit was drawn.")

        elif choice == "2":
            transform = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
            )
            test_dataset = datasets.MNIST(
                root="./data", train=False, download=True, transform=transform
            )
            test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True)

            correct = 0
            samples = 10
            for i, (data, target) in enumerate(test_loader):
                if i >= samples:
                    break
                data = data.to(recognizer.device)
                with torch.no_grad():
                    outputs = recognizer.model(data)
                    _, predicted = torch.max(outputs, 1)
                    if predicted.item() == target.item():
                        correct += 1

            print(f"\nTested on {samples} random MNIST samples")
            print(f"Correct predictions: {correct}/{samples}")

        elif choice == "3":
            epochs = int(input("Enter number of epochs (default 5): ") or "5")
            recognizer.train(epochs=epochs)

        elif choice == "4":
            image_path = input("Enter image file path: ").strip()
            if os.path.exists(image_path):
                digit, confidence, probs = recognizer.predict(image_path)
                print(f"\nPredicted digit: {digit}")
                print(f"Confidence: {confidence * 100:.2f}%")
                print("\nAll probabilities:")
                for i, p in enumerate(probs):
                    print(f"  {i}: {p * 100:.2f}%")
            else:
                print(f"File not found: {image_path}")

        elif choice.lower() == "q":
            print("Goodbye!")
            break

        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
