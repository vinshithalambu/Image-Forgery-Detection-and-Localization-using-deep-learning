@echo off
cd /d %~dp0
call forgery_env\Scripts\activate
streamlit run app.py
pause