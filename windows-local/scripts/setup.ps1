<#
dubapp 설치(윈도 + NVIDIA GPU). 저장소를 받은 그대로 한 번 실행한다(windows-local\1_install_dubapp.cmd 를 더블클릭).
이미 된 것은 확인만 하고 건너뛰므로 중간에 끊겨도 다시 실행하면 이어서 한다. 다 끝나면 third_party\.setup_ok 를 쓴다.

  1. 파이썬 3.11 64비트(없으면 winget 으로 설치)
  2. 저장소 가상환경(.venv): torch cu128, 서버·번역·섞기 패키지 (pipeline\requirements.txt,
     constraints-dubpipe.txt 의 검증한 판으로 고정)
  3. 에이전트 패키지(LangChain, LangGraph, MCP, BM25, sentence-transformers), uv, deno, 최신 yt-dlp
  4. ffmpeg(PATH 에 없으면 third_party\ffmpeg 에 받음)
  5. LatentSync 1.5(third_party\LatentSync): 코드(고정 커밋), 파이썬 3.10 가상환경, torch cu121, 패키지, 가중치
  6. 앞단 가상환경(third_party\front\.venv): torch 2.8.0 cu128, WhisperX 3.8.6, audio-separator(Mel-Band RoFormer)
     (pipeline\requirements-front.txt)
  7. MOSS-TTS 4B 가상환경(third_party\MOSS-TTS\.venv): torch 2.9.1 cu128, transformers 5.0.0 (pipeline\requirements-moss.txt)
  8. claude CLI 확인(설치·로그인은 사람이 함)

받는 양은 처음에 약 25GB 이상(가상환경 넷의 파이썬 패키지, 그중 앞단 환경이 설치 뒤 약 8GB, LatentSync 가중치 약 5GB, ffmpeg 약 0.2GB).
pip·uv 내려받기 캐시도 third_party 아래(.pip-cache, .uv-cache)에 두어 C: 가 아닌 저장소 드라이브를 쓴다.
목소리·받아쓰기·분리 모델(MOSS-TTS 약 16GB, WhisperX large-v3 약 3GB, RoFormer 약 0.9GB)은 첫 더빙 때 받는다
(HF 캐시는 사용자 폴더, RoFormer 는 저장소 models\audio-separator). 앞단 환경을 이미 만들어 두었으면 DUBAPP_FRONT_PY, 이미 받아 둔
MOSS 가중치·가상환경이 있으면 DUBAPP_MOSS_MODEL·DUBAPP_MOSS_CODEC·DUBAPP_MOSS_PY 를 windows-local\local.cmd 에 적는다.
LatentSync 를 이미 다른 곳에 설치했으면 DUBAPP_LATENTSYNC_DIR(와 DUBAPP_LATENTSYNC_PY)를 windows-local\local.cmd 에 적는다.
저장소 경로에 공백·한글·( ) 는 되지만 [ ] 는 cuDNN 이 DLL 을 못 불러와 안 되므로 처음에 멈춘다(파일 다루기는 -LiteralPath).
#>
param([switch]$FromServer)   # 2_run_dub_server.cmd 가 부를 때(끝 안내를 줄임)

$ErrorActionPreference = 'Continue'   # 외부 프로그램은 종료 코드로 본다(5.1 은 stderr 를 오류로 바꿔 멈추므로)
$ProgressPreference = 'SilentlyContinue'
# 파이썬이 UTF-8 로 내보낸 경로(한글 사용자 이름·폴더)를 그대로 받으려면 콘솔 해석도 UTF-8 이어야 한다
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8; $OutputEncoding = [Text.Encoding]::UTF8 } catch {}
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'

$SetupVersion = 5   # 설치 단계가 바뀌면 올린다(2_run_dub_server.cmd 의 SETUP_VER 도 같이). 옛 표시면 setup 을 다시 돈다
$Here = $PSScriptRoot                  # windows-local\scripts: 이 설치에만 쓰는 고정 목록·휠·마무리 스크립트
$Win = Split-Path -Parent $Here       # windows-local: 실행 파일(.cmd)
$Repo = Split-Path -Parent $Win
$App = Join-Path $Repo 'server'
$Third = Join-Path $Repo 'third_party'
$SetupOk = Join-Path $Third '.setup_ok'
$Venv = Join-Path $Repo '.venv'
$DubPy = Join-Path $Venv 'Scripts\python.exe'
$DubScripts = Join-Path $Venv 'Scripts'
$TorchCu128 = 'https://download.pytorch.org/whl/cu128'
$DubConstraints = Join-Path $Here 'constraints-dubpipe.txt'
$LsCommit = 'a229c3948406bc2cf6eaf4873e662e70c6a04746'   # bytedance/LatentSync, 2026-12-01 에 설치해 검증한 판
$TorchCu121 = 'https://download.pytorch.org/whl/cu121'
$UvVersion = '0.13.13'
$DenoVersion = '2.9.8'
$InsightfaceWheel = Join-Path $Here 'insightface-0.7.3-cp310-cp310-win_amd64.whl'
$InsightfaceSha256 = 'FE2FA6D519959196876AB9E1D9E205FEA7568666EFBA54A3C674B0C55F9AC189'
# FFmpeg-Builds(옛 BtbN) GPL 빌드(rubberband·libx264 포함). 릴리스 가지 빌드를 먼저, 그 가지가 내려가면 master 를 받는다
$FfmpegUrls = @(
    'https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-win64-gpl-8.1.zip',
    'https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip'
)
$Warnings = New-Object System.Collections.Generic.List[string]

function Step([string]$t) { Write-Host ''; Write-Host "== $t" -ForegroundColor Cyan }
function Ok([string]$t) { Write-Host "  [ok] $t" -ForegroundColor Green }
function Note([string]$t) { Write-Host "  $t" }
function Warn([string]$t) { Write-Host "  [!] $t" -ForegroundColor Yellow; $script:Warnings.Add($t) }
function Fail([string]$t) { throw $t }

function Invoke-Checked([string]$exe, [string[]]$argv) {
    & $exe @argv
    if ($LASTEXITCODE -ne 0) { Fail "실패(종료 코드 $LASTEXITCODE): $exe $($argv -join ' ')" }
}

function Test-Quiet([string]$exe, [string[]]$argv) {
    # 출력 없이 돌려 성공 여부만 본다
    if (-not $exe) { return $false }
    $null = & $exe @argv 2>&1
    return ($LASTEXITCODE -eq 0)
}

function Test-File([string]$p) { return ($p -and (Test-Path -LiteralPath $p -PathType Leaf)) }
function Test-Dir([string]$p) { return ($p -and (Test-Path -LiteralPath $p -PathType Container)) }
function Remove-Tree([string]$p) { if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Recurse -Force -ErrorAction SilentlyContinue } }
function New-Dir([string]$p) { if (-not (Test-Dir $p)) { New-Item -ItemType Directory -Force -Path $p | Out-Null } }
function Write-Ascii([string]$p, [string]$text) { [IO.File]::WriteAllText($p, $text + "`r`n", [Text.Encoding]::ASCII) }

function Get-File([string]$url, [string]$out) {
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curl) {
        & $curl.Source -L --fail --retry 3 -o $out $url
        return ($LASTEXITCODE -eq 0)
    }
    try { Invoke-WebRequest -Uri $url -OutFile $out -UseBasicParsing; return $true } catch { return $false }
}

function Test-Py64([string]$exe) {
    return (Test-Quiet $exe @('-c', "import struct, sys; sys.exit(0 if struct.calcsize('P') == 8 and sys.version_info[:2] == (3, 11) else 1)"))
}

function Find-Python311 {
    $py = Get-Command py -ErrorAction SilentlyContinue
    if ($py) {
        $exe = & $py.Source -3.11-64 -c 'import sys; print(sys.executable)' 2>$null
        if ($LASTEXITCODE -eq 0 -and $exe) {
            $exe = ([string]$exe).Trim()
            if ((Test-File $exe) -and (Test-Py64 $exe)) { return $exe }
        }
    }
    foreach ($c in @("$env:LOCALAPPDATA\Programs\Python\Python311\python.exe", "$env:ProgramFiles\Python311\python.exe")) {
        if ((Test-File $c) -and (Test-Py64 $c)) { return $c }
    }
    return $null
}

function Move-Tree([string]$src, [string]$dst) {
    # 폴더 내용을 옮긴다(이미 있는 폴더와 합침). robocopy 는 7 이하가 성공
    $null = & robocopy $src $dst /E /MOVE /NFL /NDL /NJH /NJS /NP
    if ($LASTEXITCODE -ge 8) { Fail "옮기기 실패(robocopy $LASTEXITCODE): $src -> $dst" }
    $global:LASTEXITCODE = 0
}

function Resolve-RepoPath([string]$p) {
    # config.py 와 같게: 상대 경로는 저장소 루트 기준. 끝의 \ 는 떼어 둔다(외부 프로그램 인자에서 따옴표를 먹으므로)
    if (-not [IO.Path]::IsPathRooted($p)) { $p = [IO.Path]::GetFullPath((Join-Path $Repo $p)) }
    if ($p.Length -gt 3) { $p = $p.TrimEnd('\') }
    return $p
}

function Test-Ffmpeg([string]$bin) {
    # 그 폴더의 ffmpeg·ffprobe 가 둘 다 실제로 실행되는지(받기·옮기기가 끊겨 잘린 파일을 거름)
    $ff = Join-Path $bin 'ffmpeg.exe'
    $fp = Join-Path $bin 'ffprobe.exe'
    return ((Test-File $ff) -and (Test-File $fp) -and (Test-Quiet $ff @('-hide_banner', '-version')) -and (Test-Quiet $fp @('-hide_banner', '-version')))
}

try {
    Write-Host "dubapp 설치: $Repo" -ForegroundColor Cyan
    # cuDNN 9 는 자기 DLL 이 든 경로에 [ ] 가 있으면 하위 DLL 을 불러오지 못한다(Cannot load symbol cudnnGetVersion).
    # 공백·한글·( ) 는 된다(2026-12-09 확인). 받을 것을 다 받은 뒤에 멈추지 않도록 맨 먼저 본다
    if ($Repo -match '[\[\]]') {
        Fail "저장소 경로에 [ 나 ] 가 있습니다: $Repo  이 경로에서는 GPU 라이브러리(cuDNN)가 DLL 을 불러오지 못해 목소리 분리부터 멈춥니다. C:\dub 처럼 [ ] 가 없는 경로로 저장소 폴더를 옮긴 뒤 다시 실행하세요."
    }
    New-Dir $Third
    Remove-Item -LiteralPath $SetupOk -Force -ErrorAction SilentlyContinue   # 이번 실행이 끝까지 가야 다시 생긴다
    # 내려받기 캐시를 저장소 드라이브에(사용자가 따로 정했으면 그대로). uv 는 캐시와 가상환경이 같은 드라이브면 하드링크로 깐다
    if (-not $env:PIP_CACHE_DIR) { $env:PIP_CACHE_DIR = Join-Path $Third '.pip-cache' }
    if (-not $env:UV_CACHE_DIR) { $env:UV_CACHE_DIR = Join-Path $Third '.uv-cache' }

    # ------------------------------------------------------------------ GPU
    Step 'NVIDIA GPU'
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        $gpu = & $smi.Source --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>$null
        Ok "$gpu"
    } else {
        Warn 'NVIDIA GPU(nvidia-smi)를 찾지 못했습니다. 분리·받아쓰기·목소리·입모양은 GPU 가 있어야 제 속도로 돕니다(GPU 없이 대화 에이전트만 고칠 때는 windows-local\run_chat_dev_server_no_gpu.cmd).'
    }

    # ------------------------------------------------------------------ 파이썬 3.11
    Step '파이썬 3.11(64비트)'
    $py311 = Find-Python311
    if (-not $py311) {
        $winget = Get-Command winget -ErrorAction SilentlyContinue
        if (-not $winget) { Fail '64비트 파이썬 3.11 이 없습니다. https://www.python.org/downloads/ 에서 3.11(Windows installer 64-bit)을 설치한 뒤 다시 실행하세요.' }
        Note '64비트 파이썬 3.11 이 없어 winget 으로 설치합니다(사용자 계정에만).'
        & $winget.Source install -e --id Python.Python.3.11 --scope user --silent --accept-package-agreements --accept-source-agreements
        $py311 = Find-Python311
        if (-not $py311) { Fail '파이썬 3.11 설치 뒤에도 찾지 못했습니다. 이 창을 닫고 1_install_dubapp.cmd 를 다시 실행하세요.' }
    }
    Ok $py311

    # ------------------------------------------------------------------ 저장소 가상환경(.venv)
    Step '가상환경 .venv(torch cu128, 서버·번역·섞기)'
    # pipeline\requirements.txt 는 버전이 열려 있어서, 검증한 판 목록으로 묶는다(pip 가 이 환경변수를 따름).
    # pip 는 이 값을 공백으로 끊어 읽으므로 경로 대신 file:/// 주소로 준다(공백·한글은 %XX 로 바뀜)
    $env:PIP_CONSTRAINT = ([Uri]$DubConstraints).AbsoluteUri
    if (-not (Test-File $DubPy)) { Invoke-Checked $py311 @('-m', 'venv', $Venv) }
    if (-not (Test-File $DubPy)) { Fail "가상환경이 만들어지지 않았습니다: $DubPy" }
    # torch 는 CUDA 판 색인에서 먼저(분리·받아쓰기는 앞단 환경, 목소리는 MOSS 환경에서 따로 돈다)
    Invoke-Checked $DubPy @('-m', 'pip', 'install', 'torch', 'torchaudio', '--index-url', $TorchCu128)
    Invoke-Checked $DubPy @('-m', 'pip', 'install', '-r', (Join-Path $Repo 'pipeline\requirements.txt'), '--extra-index-url', $TorchCu128)
    Ok $DubPy

    # ------------------------------------------------------------------ 에이전트 패키지·도구
    Step '에이전트 패키지, uv, deno, yt-dlp'
    Invoke-Checked $DubPy @('-m', 'pip', 'install', '-r', (Join-Path $App 'requirements-agent.txt'),
        'sentence-transformers==6.3.0', "uv==$UvVersion", "deno==$DenoVersion")
    Remove-Item Env:PIP_CONSTRAINT -ErrorAction SilentlyContinue
    # yt-dlp 는 유튜브 쪽이 자주 바뀌어서 늘 최신으로(서버는 PATH 보다 이 가상환경의 yt-dlp 를 먼저 씀).
    # 유튜브를 풀 JS 런타임은 deno(위에서 넣음). PATH 의 node 는 22 이상일 때만 yt-dlp 가 쓴다
    Invoke-Checked $DubPy @('-m', 'pip', 'install', '-U', 'yt-dlp[default]')
    Ok "yt-dlp JS 런타임: deno $(Join-Path $DubScripts 'deno.exe')"
    $Uv = Join-Path $DubScripts 'uv.exe'

    # ------------------------------------------------------------------ ffmpeg
    Step 'ffmpeg'
    # 실행 때와 같은 순서로 본다: PATH 에 있는 것이 먼저, 없으면 third_party\ffmpeg(config.py 가 PATH 맨 뒤에 붙임)
    $localBin = Join-Path $Third 'ffmpeg\bin'
    $sysFf = Get-Command ffmpeg -ErrorAction SilentlyContinue
    $sysProbe = Get-Command ffprobe -ErrorAction SilentlyContinue
    if (-not ($sysFf -and $sysProbe) -and -not (Test-Ffmpeg $localBin)) {
        Remove-Tree (Join-Path $Third 'ffmpeg')   # 끊겨 남은 반쪽 설치는 지우고 새로 받는다
        $tmp = Join-Path $Third '_ffmpeg_tmp'
        $got = $false
        foreach ($url in $FfmpegUrls) {
            Remove-Tree $tmp
            New-Dir $tmp
            $zip = Join-Path $tmp 'ffmpeg.zip'
            Note "ffmpeg 받는 중: $url"
            if (-not (Get-File $url $zip)) { Note '  받지 못해 다음 주소로'; continue }
            Invoke-Checked 'tar.exe' @('-xf', $zip, '-C', $tmp)
            $bin = Get-ChildItem -LiteralPath $tmp -Directory | ForEach-Object { Join-Path $_.FullName 'bin' } |
                Where-Object { Test-File (Join-Path $_ 'ffmpeg.exe') } | Select-Object -First 1
            if (-not $bin) { Note '  압축 안에 bin\ffmpeg.exe 가 없어 다음 주소로'; continue }
            Move-Tree $bin $localBin
            $got = $true
            break
        }
        Remove-Tree $tmp
        if (-not $got -or -not (Test-Ffmpeg $localBin)) { Fail 'ffmpeg 를 받지 못했습니다. 인터넷 연결을 확인하고 다시 실행하세요.' }
    }
    $ff = if ($sysFf) { $sysFf.Source } else { Join-Path $localBin 'ffmpeg.exe' }
    $fp = if ($sysProbe) { $sysProbe.Source } else { Join-Path $localBin 'ffprobe.exe' }
    Ok "$ff"
    Ok "$fp"
    $encoders = & $ff -hide_banner -encoders 2>$null | Out-String
    if ($encoders -notmatch '\slibx264\s') {
        Fail "PATH 의 ffmpeg 에 libx264 인코더가 없습니다(립싱크·결과 영상에 필요): $ff  이 ffmpeg 를 PATH 에서 빼고 setup 을 다시 실행하면 libx264 가 든 빌드를 third_party\ffmpeg 에 받습니다."
    }
    $filters = & $ff -hide_banner -filters 2>$null | Out-String
    if ($filters -notmatch '\srubberband\s') {
        Warn "이 ffmpeg 에는 rubberband 필터가 없어 길이 맞추기가 atempo 로 대신합니다(음질이 조금 다름): $ff"
    }

    # ------------------------------------------------------------------ LatentSync 1.5
    Step 'LatentSync 1.5(입모양)'
    $LsDir = if ($env:DUBAPP_LATENTSYNC_DIR) { Resolve-RepoPath $env:DUBAPP_LATENTSYNC_DIR } else { Join-Path $Third 'LatentSync' }
    $LsPyGiven = [bool]$env:DUBAPP_LATENTSYNC_PY
    $LsPy = if ($LsPyGiven) { Resolve-RepoPath $env:DUBAPP_LATENTSYNC_PY } else { Join-Path $LsDir '.venv\Scripts\python.exe' }
    $Marker = Join-Path $LsDir '.dubapp_commit'
    Note "위치: $LsDir"
    if ("$LsDir $LsPy" -match '[\[\]]') { Fail "LatentSync 경로에 [ 나 ] 가 있습니다(cuDNN 이 DLL 을 불러오지 못함): $LsDir" }

    $have = if (Test-File $Marker) { (Get-Content -LiteralPath $Marker -Raw).Trim() } else { '' }
    $ownClone = (-not $have) -and (Test-Dir (Join-Path $LsDir '.git')) -and (Test-File (Join-Path $LsDir 'latentsync\whisper\audio2feature.py'))
    if ($ownClone) {
        $git = Get-Command git -ErrorAction SilentlyContinue
        $head = if ($git) { (& $git.Source -C $LsDir rev-parse HEAD 2>$null | Out-String).Trim() } else { '' }
        if ($head -and $head -ne $LsCommit) {
            Warn "이미 있는 LatentSync git 클론이 검증한 커밋과 다릅니다($($head.Substring(0, 7)), 검증한 판 $($LsCommit.Substring(0, 7))). 코드는 건드리지 않고 그대로 씁니다."
        }
        Ok '코드(이미 있는 git 클론을 그대로 씀)'
    } elseif ($have -ne $LsCommit) {
        Note "코드 받는 중(bytedance/LatentSync $($LsCommit.Substring(0, 7)))"
        $tmp = Join-Path $Third '_latentsync_tmp'
        Remove-Tree $tmp
        New-Dir $tmp
        $zip = Join-Path $tmp 'latentsync.zip'
        if (-not (Get-File "https://codeload.github.com/bytedance/LatentSync/zip/$LsCommit" $zip)) { Fail 'LatentSync 코드를 받지 못했습니다.' }
        Invoke-Checked 'tar.exe' @('-xf', $zip, '-C', $tmp)
        $src = Join-Path $tmp "LatentSync-$LsCommit"
        if (-not (Test-Dir $src)) { Fail "압축 안에 LatentSync-$LsCommit 폴더가 없습니다." }
        New-Dir $LsDir
        Move-Tree $src $LsDir
        Remove-Tree $tmp
        Write-Ascii $Marker $LsCommit   # 다 옮긴 뒤에만 쓴다(끊기면 다음에 다시 받음)
        Ok '코드'
    } else {
        Ok '코드'
    }

    # 파이썬 파일은 있는데 실행이 안 되면(가상환경을 다른 PC·계정에서 복사, uv 가 받은 파이썬을 지움 등) 새로 만든다
    if ((Test-File $LsPy) -and -not (Test-Quiet $LsPy @('-c', 'import sys')) -and -not $LsPyGiven) {
        Note 'LatentSync 가상환경이 깨져 있어 새로 만듭니다.'
        Remove-Item -LiteralPath $LsPy -Force -ErrorAction SilentlyContinue
    }
    if (-not (Test-File $LsPy)) {
        if ($LsPyGiven) { Fail "DUBAPP_LATENTSYNC_PY 가 가리키는 파이썬이 없습니다: $LsPy" }
        Note '파이썬 3.10 가상환경 만드는 중(uv 가 파이썬 3.10 도 받음)'
        Invoke-Checked $Uv @('venv', '--clear', '--managed-python', '--python', '3.10', (Join-Path $LsDir '.venv'))
    }
    if (-not (Test-Quiet $LsPy @('-c', 'import sys'))) { Fail "LatentSync 파이썬이 실행되지 않습니다: $LsPy" }
    Ok $LsPy

    if (-not (Test-Quiet $LsPy @('-c', "import torch, sys; sys.exit(0 if torch.__version__ == '2.5.1+cu121' else 1)"))) {
        # CPU 판 등 다른 2.5.1 이 깔려 있으면 uv 가 '이미 만족'으로 넘기므로 다시 깔게 한다
        Note 'torch 2.5.1(cu121) 설치 중'
        Invoke-Checked $Uv @('pip', 'install', '--python', $LsPy, '--reinstall-package', 'torch', '--reinstall-package', 'torchvision',
            'torch==2.5.1', 'torchvision==0.20.1', '--index-url', $TorchCu121)
        if (-not (Test-Quiet $LsPy @('-c', "import torch, sys; sys.exit(0 if torch.__version__ == '2.5.1+cu121' else 1)"))) {
            Fail 'torch 2.5.1+cu121 을 설치했는데도 확인되지 않습니다.'
        }
    }
    Ok 'torch 2.5.1+cu121'

    Note '패키지 확인(이 PC 에서 돌던 판으로 고정)'
    Invoke-Checked $Uv @('pip', 'install', '--python', $LsPy, '-r', (Join-Path $Here 'requirements-latentsync.txt'),
        '-c', (Join-Path $Here 'constraints-torch.txt'))
    # opencv-python(face-alignment 가 요구)과 headless 가 같은 cv2 폴더를 쓴다. 검증한 상태(headless 4.11)로 맞춘다
    $cvOk = "import sys, cv2, cv2.version as v; sys.exit(0 if cv2.__version__ == '4.11.0' and v.headless else 1)"
    if (-not (Test-Quiet $LsPy @('-c', $cvOk))) {
        Invoke-Checked $Uv @('pip', 'install', '--python', $LsPy, '--reinstall-package', 'opencv-python-headless',
            'opencv-python-headless==4.11.0.86')
    }
    if (-not (Test-Quiet $LsPy @('-c', 'import insightface'))) {
        # PyPI 에는 소스만 있어 C++ 빌드 도구가 필요하므로, 같은 소스(insightface 0.7.3 sdist)로 미리 빌드한 휠을 쓴다
        $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $InsightfaceWheel).Hash
        if ($hash -ne $InsightfaceSha256) { Fail "insightface 휠의 sha256 이 다릅니다: $hash" }
        Invoke-Checked $Uv @('pip', 'install', '--python', $LsPy, '--no-deps', $InsightfaceWheel)
    }
    Ok '패키지'

    Note '가중치 확인(처음이면 약 5GB 받음)'
    Invoke-Checked $LsPy @((Join-Path $Here 'setup_latentsync.py'), $LsDir)

    # ------------------------------------------------------------------ 앞단(분리·받아쓰기)
    Step '앞단 환경(Mel-Band RoFormer 분리, WhisperX 받아쓰기)'
    $FrontPyGiven = [bool]$env:DUBAPP_FRONT_PY
    $FrontPy = if ($FrontPyGiven) { Resolve-RepoPath $env:DUBAPP_FRONT_PY } else { Join-Path $Third 'front\.venv\Scripts\python.exe' }
    if (-not (Test-File $FrontPy)) {
        if ($FrontPyGiven) { Fail "DUBAPP_FRONT_PY 가 가리키는 파이썬이 없습니다: $FrontPy" }
        Note '파이썬 3.11 가상환경 만드는 중'
        Invoke-Checked $Uv @('venv', '--clear', '--managed-python', '--python', '3.11', (Join-Path $Third 'front\.venv'))
    }
    if (-not (Test-Quiet $FrontPy @('-c', 'import sys'))) { Fail "앞단 파이썬이 실행되지 않습니다: $FrontPy" }
    # whisperx 는 __init__ 이 지연 import 라서 실제로 쓰는 받아쓰기·정렬 모듈까지 올려 본다
    $frontOk = "import sys, torch, whisperx.asr, whisperx.alignment, audio_separator.separator, soundfile; sys.exit(0 if torch.cuda.is_available() and torch.__version__.startswith('2.8') else 1)"
    if (Test-Quiet $FrontPy @('-c', $frontOk)) {
        Ok "앞단 환경 있음: $FrontPy"
    } else {
        Invoke-Checked $Uv @('pip', 'install', '--python', $FrontPy, '--index-strategy', 'unsafe-best-match',
            '-r', (Join-Path $Repo 'pipeline\requirements-front.txt'), '--constraint', (Join-Path $Here 'constraints-front.txt'))
        if (-not (Test-Quiet $FrontPy @('-c', $frontOk))) { Fail "앞단 환경 확인 실패(torch 2.8 CUDA·whisperx·audio-separator): $FrontPy" }
        Ok $FrontPy
    }

    # ------------------------------------------------------------------ MOSS-TTS 4B
    Step 'MOSS-TTS 4B(목소리 합성)'
    $MossPyGiven = [bool]$env:DUBAPP_MOSS_PY
    $MossPy = if ($MossPyGiven) { Resolve-RepoPath $env:DUBAPP_MOSS_PY } else { Join-Path $Third 'MOSS-TTS\.venv\Scripts\python.exe' }
    if (-not (Test-File $MossPy)) {
        if ($MossPyGiven) { Fail "DUBAPP_MOSS_PY 가 가리키는 파이썬이 없습니다: $MossPy" }
        Note '파이썬 3.12 가상환경 만드는 중(uv 가 파이썬 3.12 도 받음)'
        Invoke-Checked $Uv @('venv', '--clear', '--managed-python', '--python', '3.12', (Join-Path $Third 'MOSS-TTS\.venv'))
    }
    if (-not (Test-Quiet $MossPy @('-c', 'import sys'))) { Fail "MOSS-TTS 파이썬이 실행되지 않습니다: $MossPy" }
    # 따로 만들어 둔 환경(DUBAPP_MOSS_PY)은 돌기만 하면 판을 건드리지 않는다. 없는 패키지가 있을 때만 고정 판으로 채운다
    $mossOk = "import sys, torch, transformers, soundfile, numpy; sys.exit(0 if torch.cuda.is_available() and transformers.__version__.startswith('5.') else 1)"
    if ($MossPyGiven -and (Test-Quiet $MossPy @('-c', $mossOk))) {
        Ok "이미 있는 MOSS 환경 그대로 씀: $MossPy"
    } else {
        Invoke-Checked $Uv @('pip', 'install', '--python', $MossPy, '--index-strategy', 'unsafe-best-match',
            '-r', (Join-Path $Repo 'pipeline\requirements-moss.txt'))
        Ok $MossPy
    }

    # ------------------------------------------------------------------ claude
    Step 'claude CLI(번역·대화 에이전트)'
    $claude = Get-Command claude -ErrorAction SilentlyContinue
    if ($claude) {
        $ver = & $claude.Source --version 2>$null
        Ok "$($claude.Source) $ver"
        Note '로그인이 안 돼 있으면 새 창에서 claude 를 한 번 실행해 로그인하세요.'
    } else {
        Warn 'claude 가 없습니다. PowerShell 에서  irm https://claude.ai/install.ps1 | iex  로 설치하고 claude 를 한 번 실행해 로그인하세요(대본 번역과 대화 에이전트가 씀). OpenAI 호환 서버를 쓰려면 server\llm.json(llm.json.example 참고).'
    }

    # ------------------------------------------------------------------ 끝
    Write-Ascii $SetupOk "dubapp setup $SetupVersion $(Get-Date -Format s)"
    Step '끝'
    if ($Warnings.Count) {
        Write-Host '  확인할 것:' -ForegroundColor Yellow
        foreach ($w in $Warnings) { Write-Host "   - $w" -ForegroundColor Yellow }
    }
    if (-not $FromServer) {
        Write-Host '  다음:'
        Write-Host "   1. 크롬 chrome://extensions, 개발자 모드 켜기, '압축해제된 확장 프로그램을 로드합니다', 폴더 $Repo\extension"
        Write-Host "   2. $Win\2_run_dub_server.cmd 실행"
        Write-Host '   3. 유튜브 영상 오른쪽 아래 한국어 더빙 버튼'
    }
    exit 0
} catch {
    Write-Host ''
    Write-Host "[설치 실패] $($_.Exception.Message)" -ForegroundColor Red
    Write-Host '  위 메시지를 보고 고친 뒤 1_install_dubapp.cmd 를 다시 실행하면 된 부분은 건너뛰고 이어서 합니다.'
    exit 1
}
