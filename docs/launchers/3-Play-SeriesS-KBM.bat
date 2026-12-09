@echo off
rem Play: Series S, Keyboard + Mouse. Shared body: play.bat (this folder).
set "PLAY_TITLE=Series S (Keyboard + Mouse)"
set "PLAY_CONSOLE=series-s"
set "PLAY_LOG=seriess-kbm"
set "PLAY_MODE=Keyboard + Mouse (PC key prompts, direct 1:1 mouse, keyboard driving)"
set "LARP_CONTROLS=mnk"
set "LARP_CONTROLS_INI=%~dp0controls.ini"
set "LARP_PROMPTS=keys"
set "LARP_MOUSE_CAMERA=direct"
set "LARP_KEYBOARD_DRIVING=1"
set "LARP_VEHICLE_AUTO_CENTER=0"
call "%~dp0play.bat" %*
exit /b %ERRORLEVEL%
