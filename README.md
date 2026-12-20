# Promptception

A GPT-style transformer built from scratch in PyTorch, then attacked for training-data privacy (secret extraction, membership interference) and defended with DP-SGD. Plan and backlog: [docs/P1_README.md](docs/P1_README.md).

## Setup

Python 3.11+, Git Bash, Node.js (Prettier)

1. Clone the repo and create a virtual environment:

   ```bash
   git clone https://github.com/hrothschild5/Promptception.git
   cd project
   python -m venv .venv
   source .venv/Scripts/activate   # macOS/Linux: source .venv/bin/activate
   ```

2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   ```

   On Windows this installs CPU-only PyTorch. If you have an NVIDIA GPU, reinstall torch with the command from https://pytorch.org/get-started/locally/.

3. Create your local env file. Never commit `.env`.

   ```bash
   cp .env-example .env
   ```

4. Run the tests:

   ```bash
   python -m pytest -q
   ```

## Formatting

Prettier formats Markdown, YAML and JSON (settings in `.prettierrc`).

- **VS Code:** install the "Prettier - Code formatter" extension. `.vscode/settings.json` turns on format-on-save. Open the repo folder itself in VS Code, not a parent folder, or the settings won't apply.
- **Command line:** `npx prettier@3 --check .` to check, `npx prettier@3 --write .` to fix.

## Adding a dependency

Install it with the venv active, add its pinned line (`package==version`, from `pip freeze`) to `requirements.txt`, and commit that change.
