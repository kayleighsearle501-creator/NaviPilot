@echo off
setlocal

:: 切换到脚本所在目录，避免依赖本机绝对路径。
cd /d "%~dp0"

:: 如果项目目录下存在 .venv，则自动激活；否则使用当前 Python 环境。
if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
)

python -m streamlit run app.py --server.runOnSave true

endlocal
