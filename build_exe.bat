@echo off
REM Put this file next to f1_texture_studio.py, then double-click it.
REM Needs Python 3.9+ from python.org (tick "Add Python to PATH" when installing).
python -m pip install --upgrade pyinstaller pillow numpy tkinterdnd2 sv-ttk
if errorlevel 1 goto fail
python -m PyInstaller --onefile --windowed --name F1TextureStudio --collect-all tkinterdnd2 --collect-all sv_ttk f1_texture_studio.py
if errorlevel 1 goto fail
echo.
echo Done. Your program is dist\F1TextureStudio.exe
pause
exit /b 0
:fail
echo Build failed - see the messages above.
pause
