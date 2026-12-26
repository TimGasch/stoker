@echo off
rem stoker run NAME --verbose, stoker list, stoker serve NAME ... see tools\models.py
if not defined STOKER_PYTHON set "STOKER_PYTHON=python"
rem leaving the batch file first avoids the question "Terminate batch job?" after Ctrl+C
goto #_undefined_# 2>nul || "%STOKER_PYTHON%" "%~dp0tools\models.py" %*
