@echo off
echo Creating python virtual environment (venv) in .\venv...
python -m venv venv

echo Activating virtual environment...
call .\venv\Scripts\activate.bat

echo Upgrading pip and installing packaging tools...
python -m pip install --upgrade pip
pip install setuptools wheel Cython packaging

echo Installing PyTorch 2.6.0 with CUDA 12.4 support...
pip install torch --index-url https://download.pytorch.org/whl/cu124

echo Installing remaining requirements from requirements.txt...
pip install -r requirements.txt

echo Starting ASR WebSocket Server...
set ASR_DEVICE=cuda
python server.py
pause
