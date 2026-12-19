@echo off
REM Limit the guided check to this one process tree.
setlocal DisableDelayedExpansion
REM Never pass arbitrary simulator or motion options to the underlying launcher.
if not "%~1"=="" (
    REM A study always has exactly one fixed configuration.
    echo Run launch_gesture_study.bat without arguments for the anchored eye check.
    exit /b 2
)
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
