# setup_local.ps1
# Automate local setup for ASR Server on Windows using Python venv

Write-Host "Creating python virtual environment (venv) in .\venv..." -ForegroundColor Cyan
python -m venv venv

Write-Host "Activating virtual environment..." -ForegroundColor Cyan
. .\venv\Scripts\Activate.ps1

Write-Host "Upgrades pip and installing packaging tools..." -ForegroundColor Cyan
python -m pip install --upgrade pip
pip install setuptools wheel Cython packaging

Write-Host "Installing PyTorch 2.7.0+ with CUDA 12.8 support (compatible with Blackwell RTX 5070)..." -ForegroundColor Cyan
pip install "torch>=2.7.0" --index-url https://download.pytorch.org/whl/cu128

Write-Host "Installing remaining requirements from requirements.txt..." -ForegroundColor Cyan
pip install -r requirements.txt

Write-Host "Starting ASR WebSocket Server..." -ForegroundColor Green
$env:ASR_DEVICE="cuda"
python server.py
