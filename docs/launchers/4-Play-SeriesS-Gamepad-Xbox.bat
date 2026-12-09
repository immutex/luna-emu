@echo off
rem Play: Series S, Xbox Gamepad. Shared body: play.bat (this folder).
set "PLAY_TITLE=Series S (Xbox Gamepad)"
set "PLAY_CONSOLE=series-s"
set "PLAY_LOG=seriess-xbox"
set "PLAY_MODE=Xbox Gamepad (A/B/X/Y prompts, mouse cursor free)"
set "LARP_CONTROLS=pad"
set "LARP_PROMPTS=xbox"
set "LARP_KEYBOARD_DRIVING=0"
call "%~dp0play.bat" %*
exit /b %ERRORLEVEL%
