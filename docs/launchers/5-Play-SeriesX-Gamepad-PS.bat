@echo off
rem Play: Series X, PlayStation DualSense/DS4. Shared body: play.bat (this folder).
set "PLAY_TITLE=Series X (PlayStation DualSense/DS4)"
set "PLAY_CONSOLE=series-x"
set "PLAY_LOG=seriesx-ps"
set "PLAY_MODE=PlayStation Gamepad (Cross/Circle/Square/Triangle + DualSense triggers)"
set "LARP_CONTROLS=pad"
set "LARP_PROMPTS=playstation"
set "LARP_DS_TRIGGERS=1"
set "LARP_KEYBOARD_DRIVING=0"
call "%~dp0play.bat" %*
exit /b %ERRORLEVEL%
