# Agent Instructions - Local Version

This directory contains the local desktop application for handwritten digit recognition.

## Project Overview

- **Type**: Desktop GUI application (pygame)
- **Purpose**: Local digit recognition with interactive drawing canvas
- **Model**: PyTorch CNN trained on MNIST

## Tech Stack

- GUI: pygame
- ML: PyTorch
- Package Manager: uv
- Deployment: Standalone desktop app

## File Structure

```
local_version/
├── inference.py        # Main application with GUI
├── train.py            # Training script
├── model/              # Model files
│   └── mnist_cnn_model.pth
├── pyproject.toml     # Project configuration (uv)
├── requirements.txt    # Dependencies (backup)
├── venv/               # Virtual environment
└── AGENTS.md          # This file
```

## Running the Application (uv)

```bash
cd local_version

# Run inference (GUI)
uv run inference.py

# Run inference with CLI (image file)
uv run inference.py --image path/to/image.png

# Train model
uv run train.py

# Or activate venv and run directly
source venv/bin/activate
python inference.py
```

## GUI Controls

- **Mouse drag**: Draw digit on canvas
- **SPACE/ENTER**: Predict the drawn digit
- **ESC**: Clear canvas
- **1**: Test on 1 MNIST sample
- **0**: Test on 10 MNIST samples

## Development Guidelines

- Keep the pygame event loop clean and responsive
- Separate model inference from UI code
- Handle window close events properly
- Use proper image preprocessing for canvas input
- Model expects 28x28 grayscale input normalized to [-1, 1]
- Canvas drawing is inverted (white on black → black on white)

## Code Style

Follow the root AGENTS.md code style guidelines. Additional pygame-specific:
- Use pygame.font for text rendering
- Handle all pygame event types properly
- Use clock.tick(60) for consistent frame rate
