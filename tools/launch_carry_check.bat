@echo off
REM Isolate this opt-in from later launches in the same terminal.
setlocal DisableDelayedExpansion
REM Start anchored even if an earlier shell requested walking.
set "CARRY_MODE=--preview"
REM Reject extra arguments, including a quoted empty slot hiding a later option.
if not "%~2"=="" goto :usage
REM Removing quotes above cannot distinguish an empty argument from an absent one.
if not "%2"=="" goto :usage
REM Only accept an explicit walk request, never generic simulator options.
if not "%~1"=="" if /i not "%~1"=="--move" goto :usage
REM With no input use the stationary preview and leave FACE disarmed at startup.
if "%*"=="" goto :configure
REM Check the full spelling because cmd also treats equals and commas as delimiters.
if /i not "%*"=="--move" if /i not "%*"==""--move"" goto :usage
REM Use a fixed mode token instead of forwarding user input to another batch file.
set "CARRY_MODE=--move"

:configure
REM Request contact-based grasping. The host uses physical contacts from both hands.
set "G1_GRASP_MODE=physical"
REM Request the delivery observer only for this process tree.
set "G1_DELIVERY_EYE_CHECK=1"
REM Keep the ordinary FACE recognizer, independent of other study settings.
set "G1_FACE_STUDY_PREVIEW=0"
REM Do not cue extra attempts during the delivery.
set "G1_FACE_RETRY_PREVIEW=0"
REM Use normal turn confirmation for the comparison.
set "G1_FACE_VERIFY_TURNS=0"
REM Suppress follow-up prompts inherited from a guided study.
set "G1_FACE_FOLLOW_UP=0"
REM Observe continuous facial commands.
set "G1_FACE_MODE=hold"
REM Keep gaze controls in the same hold mode.
set "G1_GAZE_MODE=hold"
REM The comparison requires bilateral lid tightening for Forward.
set "G1_FACE_FORWARD_GESTURE=squint"
REM Do not inherit an enabled behavioral recorder.
set "G1_RECORD_BEHAVIOR=0"
REM Reuse the shelf challenge, facial and gaze launchers with recording disabled.
call "%~dp0launch_warehouse_delivery.bat" %CARRY_MODE% --no-recording
REM Return installation and simulator errors to the caller.
exit /b %ERRORLEVEL%

:usage
REM Stop before the warehouse launcher on unsupported options.
echo Usage: launch_carry_check.bat [--move]
REM Use the same argument error code as the other gesture launchers.
exit /b 2
