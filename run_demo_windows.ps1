# 시연 영상용: 내 컴퓨터에서 체크리스트 웹 화면을 띄운다.
# 사용법: 저장소 폴더에서  powershell -ExecutionPolicy Bypass -File .\run_demo_windows.ps1
# 브라우저가 열리면 RFP 파일을 올리고, 화면 녹화(Win + Alt + R 또는 Win + Shift + S의 녹화)로 찍으면 된다.
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
if (-not (Test-Path ".venv")) { python -m venv .venv }
& .\.venv\Scripts\python.exe -m pip install -q -r requirements.txt
do {
  $sec = Read-Host "Anthropic API 키" -AsSecureString
  $key = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec))
  if (-not $key.StartsWith("sk-ant-")) { Write-Host "키가 비어 있거나 sk-ant- 로 시작하지 않습니다. 다시 붙여 넣어 주세요." }
} until ($key.StartsWith("sk-ant-"))
$env:ANTHROPIC_API_KEY = $key; $key = $null
$env:LLM_PROVIDER = "anthropic"; $env:ANTHROPIC_MODEL = "claude-haiku-5-5"; $env:AGENT_VARIANT = "v3"
Start-Process "http://127.0.0.1:8000/"
Write-Host "브라우저에서 http://127.0.0.1:8000/ 이 열립니다. 끝내려면 이 창에서 Ctrl+C."
try { & .\.venv\Scripts\python.exe -m uvicorn api.main:app --port 8000 } finally { Remove-Item Env:\ANTHROPIC_API_KEY -ErrorAction SilentlyContinue }
