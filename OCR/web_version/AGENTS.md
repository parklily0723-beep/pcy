# Agent Instructions - Web Version

This directory contains the web-based handwritten digit recognition application.

## Project Overview

- **Type**: Web application (Flask + HTML/JS frontend)
- **Purpose**: Browser-based digit recognition using canvas input
- **Model**: PyTorch CNN trained on MNIST

## Tech Stack

- Backend: Flask
- Frontend: HTML5 Canvas + JavaScript
- ML: PyTorch
- Package Manager: uv

## File Structure

```
web_version/
├── app.py              # Web server entry point
├── train.py            # Training script
├── model/              # Model files
│   └── mnist_cnn_model.pth
├── templates/          # HTML templates
│   └── index.html      # Main page with canvas
├── pyproject.toml      # Project configuration (uv)
├── requirements.txt    # Dependencies (backup)
└── AGENTS.md           # This file
```

## Running the Application (uv)

```bash
cd web_version

# Run web server (http://localhost:5000)
uv run app.py

# Train model
uv run train.py

# Or activate venv and run directly
source venv/bin/activate
python app.py
```

## API Endpoints

- `GET /` - Render the main page
- `POST /predict` - Predict digit from canvas image data

Request body:
```json
{
  "image": "data:image/png;base64,..."
}
```

Response:
```json
{
  "digit": 5,
  "confidence": 0.98,
  "probabilities": [0.01, 0.01, 0.02, 0.01, 0.01, 0.98, 0.01, 0.01, 0.01, 0.01]
}
```

## Development Guidelines

- Keep model inference separate from Flask routes
- Use JSON for API communication
- Ensure canvas drawing is intuitive and responsive
- Handle CORS if needed for cross-origin requests

## Code Style

Follow the root AGENTS.md code style guidelines. Additional Flask-specific:
- Use Flask app context properly
- Return proper HTTP status codes
- Handle exceptions with try/except in routes
- Use jsonify for JSON responses
