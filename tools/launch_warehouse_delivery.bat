@echo off
REM Use the existing G1 shelf scene, Quest controls and facial calibration.
REM As in the facial launcher, pass --move first to enable the walking policy.
setlocal DisableDelayedExpansion
set "G1_DELIVERY_CHALLENGE=1"
call "%~dp0launch_facial_walking.bat" %*
exit /b %ERRORLEVEL%
