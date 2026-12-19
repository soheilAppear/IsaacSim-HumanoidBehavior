@echo off
REM Limit the guided check to this one process tree.
setlocal DisableDelayedExpansion
REM Default to the original recognizer even after an experimental run.
set "G1_FACE_VERIFY_TURNS=0"
REM Only an explicit comparison can enable late confirmation of competing turns.
if /i "%~1"=="--verify-turns" set "G1_FACE_VERIFY_TURNS=1"
REM Recognize one option only and never forward user arguments to the simulator.
if not "%~1"=="" if "%G1_FACE_VERIFY_TURNS%"=="0" goto :usage
REM No motion or simulator flags may follow the comparison option.
if not "%~2"=="" goto :usage
REM Enable the ten prompts on the existing FACE panel.
set "G1_FACE_STUDY_PREVIEW=1"
REM Retry advice could cue a second gesture during a scored hold.
set "G1_FACE_RETRY_PREVIEW=0"
REM Require continuous squint, wink and release observations.
set "G1_FACE_MODE=hold"
REM Keep the gaze side of the anchored exercise in hold mode as well.
set "G1_GAZE_MODE=hold"
REM The jaw profile cannot verify a squint request.
set "G1_FACE_FORWARD_GESTURE=squint"
REM The two existing wrappers pin both previews and suppress dataset recording.
call "%~dp0launch_facial_walking.bat" --preview --no-recording
REM Preserve any launch or installation error.
exit /b %ERRORLEVEL%

:usage
REM Reject unsupported options before starting any process.
echo Usage: launch_gesture_study.bat [--verify-turns]
REM Distinguish bad flags from a failed simulator check.
exit /b 2
