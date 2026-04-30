# Agent Instructions

Guidelines for AI agents working in this repository.

## Project Structure

```
OCR/
├── inference.py            # Main inference (pygame GUI)
├── train.py                # Model training script
├── mnist_cnn_model.pth     # Trained model
├── local_version/          # Desktop app (pygame)
│   ├── inference.py
│   ├── train.py
│   └── model/
└── web_version/           # Web app (Flask)
    ├── app.py
    └── model/
```

## Running the Application

```bash
# Local version (pygame GUI)
cd local_version && uv run inference.py
cd local_version && uv run inference.py --image path/to/image.png

# Web version
cd web_version && uv run app.py  # http://localhost:5000
```

---

## Build, Lint, and Test Commands

```bash
# Install dependencies (via uv)
cd local_version && uv sync
cd web_version && uv sync

# Run all tests
pytest

# Run single test
pytest tests/test_example.py::test_function_name -v

# Run tests matching pattern
pytest -k "test_pattern"

# Lint code
ruff check .
ruff format .
```

---

## Code Style Guidelines

### General Principles
- Write clean, readable, maintainable code
- Follow PEP 8 style guidelines
- Use type hints for function signatures
- Keep functions small and focused (single responsibility)

### Formatting
- Use 4 spaces for indentation
- Maximum line length: 88 characters
- Add final newline to all files

### Imports (order: stdlib → third-party → local)
```python
import os
from typing import Optional
import torch
from mypackage import utils
```

### Type Hints
```python
def process(user_id: int, name: str) -> dict[str, Any]: ...
def get_user(user_id: int) -> Optional[User]: ...
```

### Naming Conventions
| Type | Convention | Example |
|------|------------|---------|
| Variables | snake_case | `user_id` |
| Functions | snake_case | `get_user()` |
| Classes | PascalCase | `DigitRecognizer` |
| Constants | UPPER_SNAKE_CASE | `MAX_SIZE` |
| Private | leading_underscore | `_internal()` |

### Error Handling
- Use specific exception types
- Never catch bare `except:` clauses
- Re-raise with context: `raise ValueError(...) from e`

### PyTorch Best Practices
- Use `model.eval()` before inference
- Use `torch.no_grad()` for inference
- Use `weights_only=True` when loading models

```python
def predict(self, image):
    with torch.no_grad():
        outputs = self.model(image)
    ...
```

---

## Documentation
- Use docstrings for all public classes and functions
- Follow Google-style format

---

## Testing Guidelines
- Test one thing per test function
- Use descriptive names: `test_<method>_<scenario>_<expected>`
- Follow Arrange-Act-Assert pattern
