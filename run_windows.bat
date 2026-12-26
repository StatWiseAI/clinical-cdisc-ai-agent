@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" ( py -3 -m venv .venv )
call ".venv\Scripts\activate.bat"
if not exist ".venv\.installed" ( pip install -r requirements.txt && echo ok> ".venv\.installed" )
start "" http://localhost:8501
streamlit run app.py
pause
