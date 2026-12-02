@echo off
setlocal
cd /d "%~dp0"
if defined VIRTUAL_ENV (
    "%VIRTUAL_ENV%\Scripts\python.exe" -m streamlit run app.py
    goto finish
)
if exist ".venv_rag\Scripts\python.exe" (
    ".venv_rag\Scripts\python.exe" -m streamlit run app.py
    goto finish
)
if exist "..\.venv_rag\Scripts\python.exe" (
    "..\.venv_rag\Scripts\python.exe" -m streamlit run app.py
    goto finish
)
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m streamlit run app.py
    goto finish
)
if exist "..\.venv\Scripts\python.exe" (
    "..\.venv\Scripts\python.exe" -m streamlit run app.py
    goto finish
)
echo Activate your Python environment in VS Code and run: python -m streamlit run app.py
:finish
pause
