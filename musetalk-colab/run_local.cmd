@echo off
rem Run musetalk15_en_ko_compare_local.ipynb on this PC.
rem Results: work\out   Executed notebook with outputs: work\musetalk15_en_ko_compare_local_executed.ipynb
setlocal
cd /d "%~dp0"
if not exist work mkdir work
"D:\musetalk\nb_env\Scripts\jupyter-nbconvert.exe" --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir work --output musetalk15_en_ko_compare_local_executed.ipynb musetalk15_en_ko_compare_local.ipynb
exit /b %ERRORLEVEL%
