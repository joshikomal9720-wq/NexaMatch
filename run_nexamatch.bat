
@echo off
cd /d "%~dp0"
start "NexaMatch" cmd /k ".venv\Scripts\python.exe -m streamlit run app.py"
