@echo off
REM Keep the preview choices local to this one practice session.
setlocal DisableDelayedExpansion
REM Reject motion flags and arbitrary simulator options before calling any other launcher.
if not "%~1"=="" (
    REM A fixed command also prevents accidental forwarding of a second mode flag.
    echo Run launch_gesture_practice.bat without arguments for anchored practice.
    exit /b 2
)
REM Keep feedback on the original FACE panel and preserve all fitted thresholds.
set "G1_FACE_STUDY_PREVIEW=0"
REM The retry coach and the scheduled prompts are separate exercises.
set "G1_FACE_RETRY_PREVIEW=1"
REM The observer uses sustained facial commands.
set "G1_FACE_MODE=hold"
REM Match gaze hold timing for the shared stop feedback.
set "G1_GAZE_MODE=hold"
REM A jaw-only session cannot provide a bilateral squint exercise.
set "G1_FACE_FORWARD_GESTURE=squint"
REM The existing wrappers set both preview flags and disable the dataset camera and CSV writer.
call "%~dp0launch_facial_walking.bat" --preview --no-recording
REM Propagate installation errors and the simulator exit status.
exit /b %ERRORLEVEL%
