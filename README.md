# Voices — Text-to-Speech System

A full-stack Text-to-Speech system built with PyTorch (ML), FastAPI (backend), and React (frontend).

---

## Project Structure

```
voices/
├── ml/
│   ├── data/               # Dataset loading — Dataset class, DataLoader
│   ├── models/             # Model Weights
│   └── notebooks/          # Jupyter notebooks for exploration, visualization etc.
├── backend/
│   ├── api/                # FastAPI route definitions
│   ├── services/           # TTS inference service, model loading
├── frontend/
│   └── src/                # React application
├── venv/                   # Python virtual environment (everyone creates their own)
├── requirements.txt        # Python dependencies
├── .gitignore
└── README.md
```

---

## Prerequisites

Make sure you have the following installed before starting:

- **Python** 3.10+
- **Node.js** 18+ and npm (for frontend, can skip for now)
- **Git** 2.30+

---

## Repository Setup

### 1. Check for an existing SSH key

```bash
ls ~/.ssh
```

If you see `id_ed25519.pub` or `id_rsa.pub`, you already have a key — skip to step 3.

### 2. Generate a new SSH key

```bash
ssh-keygen -t ed25519 -C "your_email@example.com"
```

Press Enter to accept the default file location and optionally set a passphrase.

### 3. Add the SSH key to GitHub

Copy your public key to the clipboard:

```bash
# Linux / WSL
cat ~/.ssh/id_ed25519.pub

# macOS
cat ~/.ssh/id_ed25519.pub | pbcopy
```

Then go to **GitHub → Settings → SSH and GPG keys → New SSH key**, paste it in, and save.

### 4. Verify the connection

```bash
ssh -T git@github.com
```

Expected output:
```
Hi <username>! You've successfully authenticated, but GitHub does not provide shell access.
```

### 5. Clone the repository

```bash
git clone git@github.com:<org>/voices.git
cd voices
```

---

## Installation

### 1. Create and activate the virtual environment

```bash
python3 -m venv venv

# Linux / macOS / WSL
source venv/bin/activate

# Windows (PowerShell)
venv\Scripts\Activate.ps1
```

You should see `(venv)` at the start of your terminal prompt.

### 2. Install PyTorch

> This step must be done **before** running `pip install -r requirements.txt`.

Check if you have an NVIDIA GPU:

```bash
nvidia-smi
```

Then install the correct version:

```bash
# With NVIDIA GPU (CUDA 12.4)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

# CPU only (no GPU)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### 3. Install all other dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify the installation

```bash
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

If you have a GPU, the second line should print `CUDA available: True`.

### 5. Install frontend dependencies

```bash
cd frontend
npm install
cd ..
```

## Daily Workflow

### Starting a new task

Always pull the latest changes from `main` before creating a branch:

```bash
git checkout main
git pull origin main
git checkout -b feature/<short-description>
```

Branch naming examples:
- `feature/mel-spectrogram`
- `feature/text-pipeline`
- `fix/audio-normalization-bug`
- `chore/update-dependencies`

### Making commits

```bash
git add . 
git commit -m "feat: implement mel spectrogram extraction"
```

Commit message format:
- `feat:` — new feature
- `fix:` — bug fix
- `chore:` — maintenance, config changes
- `docs:` — documentation only

### Pushing and opening a Pull Request

```bash
git push origin feature/<short-description>
```

Then go to **GitHub → your repository → Pull Requests → New Pull Request**:

- Base branch: `main`
- Compare branch: your feature branch
- Add a clear title and description of what you changed
- Assign at least **1 reviewer** before submitting

> Direct pushes to `main` are not allowed. All changes must go through a reviewed Pull Request.

### Keeping your branch up to date

If `main` has been updated while you were working on your branch:

```bash
git fetch origin
git rebase origin/main
```

Resolve any conflicts, then continue with `git rebase --continue`.

---

## Running the Project

### ML — Jupyter notebooks

```bash
source venv/bin/activate
jupyter lab
```

### Backend — FastAPI server

```bash
source venv/bin/activate
cd backend
uvicorn api.main:app --reload
```

The API will be available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

### Frontend — React dev server

```bash
cd frontend
npm run dev
```

The app will be available at `http://localhost:5173`.

---

## Contributing

- One branch per task — keep branches short-lived
- Every PR requires at least 1 approving review before merging
- Do not commit model checkpoints, audio files, or raw data — these are excluded in `.gitignore`
    - They should be placed on SharePoint
- Keep `requirements.txt` limited to direct dependencies only
