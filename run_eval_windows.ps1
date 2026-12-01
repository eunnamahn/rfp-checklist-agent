# RFP 체크리스트 에이전트 평가를 내 컴퓨터(Windows)에서 실행한다.
# API 키는 화면에 보이지 않게 입력받고, 이 창이 닫히면 사라진다(파일이나 채팅에 남기지 않음).
#
# 사용법: PowerShell에서 저장소 폴더로 이동한 뒤
#   powershell -ExecutionPolicy Bypass -File .\run_eval_windows.ps1
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"

$data = Read-Host "RFP 파일이 있는 폴더 경로 (예: C:\Users\me\Downloads\원본 데이터\files)"
if (-not (Test-Path $data)) { throw "폴더가 없습니다: $data" }

if (-not (Test-Path ".venv")) { python -m venv .venv }
& .\.venv\Scripts\python.exe -m pip install -q -r requirements.txt

Write-Host ""
Write-Host "설치가 끝났습니다. 아래 질문에 API 키를 붙여 넣으세요(마우스 오른쪽 클릭 또는 Ctrl+V). 붙여 넣어도 화면에는 아무것도 안 보이는 게 정상입니다."
do {
  $sec = Read-Host "Anthropic API 키" -AsSecureString
  $key = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec))
  if (-not $key.StartsWith("sk-ant-")) { Write-Host "키가 비어 있거나 sk-ant- 로 시작하지 않습니다. 다시 붙여 넣어 주세요." }
} until ($key.StartsWith("sk-ant-"))
$env:ANTHROPIC_API_KEY = $key
$key = $null
$env:ANTHROPIC_MODEL = "claude-haiku-5-5"

try {
  Write-Host "1/2 비교 기준(에이전트 없이 LLM 한 번)"
  & .\.venv\Scripts\python.exe -m eval.run_eval --data $data --provider anthropic --limit 19 --agent baseline --out eval\results_baseline
  Write-Host "2/2 에이전트 v3"
  & .\.venv\Scripts\python.exe -m eval.run_eval --data $data --provider anthropic --limit 19 --agent v3 --out eval\results_v3
} finally {
  Remove-Item Env:\ANTHROPIC_API_KEY -ErrorAction SilentlyContinue
}
Write-Host ""
Write-Host "끝났습니다. 끝났다고 채팅에 알려 주세요. 결과는 eval\results_baseline, eval\results_v3에 있습니다(키는 들어 있지 않습니다)."
