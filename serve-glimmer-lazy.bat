@echo off
setlocal
if not defined GLIMMER_MODELS_DIR set "GLIMMER_MODELS_DIR=%~dp0models"
set "MAIN_MODEL=%GLIMMER_MODELS_DIR%\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
if not exist "%MAIN_MODEL%" if exist "%~dp0..\models\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" (
    set "MAIN_MODEL=%~dp0..\models\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
)
"%~dp0build\glimmer.exe" serve ^
  -m "%MAIN_MODEL%" ^
  -md "%GLIMMER_MODELS_DIR%\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" ^
  --mmproj "%GLIMMER_MODELS_DIR%\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" ^
  --ctx 262144 ^
  --kv fp16 ^
  --ram-cache-gb 16 ^
  --host 0.0.0.0 ^
  --port 4860 ^
  --alias "Muse-Glimmer-1.5-30B" ^
  --lazy ^
  --auto-ctx ^
  --idle-unload 300 ^
  %*
