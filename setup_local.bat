@echo off
echo Creating python virtual environment (venv) in .\venv...
python -m venv venv

echo Activating virtual environment...
call .\venv\Scripts\activate.bat

echo Upgrading pip and installing packaging tools...
python -m pip install --upgrade pip
pip install setuptools wheel Cython packaging

echo Installing PyTorch 2.7.0+ with CUDA 12.8 support (compatible with Blackwell RTX 5070)...
pip install "torch>=2.7.0" --index-url https://download.pytorch.org/whl/cu128

echo Installing remaining requirements from requirements.txt...
pip install -r requirements.txt

echo Starting ASR WebSocket Server...
set ASR_DEVICE=cuda
python server.py
pause
