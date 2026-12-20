@echo off
cd /d "%~dp0"
echo Starting AI PDF Q^&A ^& Study Assistant...
python -m streamlit run app.py
pause
