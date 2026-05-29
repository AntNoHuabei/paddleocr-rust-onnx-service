param(
    [string]$DetTar = "",
    [string]$RecTar = "",
    [string]$Python = "3.11",
    [switch]$UseModelScopeOnnx = $true,
    [switch]$ConvertLocalPaddle
)

$ErrorActionPreference = "Stop"
$env:UV_HTTP_TIMEOUT = if ($env:UV_HTTP_TIMEOUT) { $env:UV_HTTP_TIMEOUT } else { "300" }

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string[]]$Arguments = @()
    )

    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed ($LASTEXITCODE): $FilePath $($Arguments -join ' ')"
    }
}

$Root = Split-Path -Parent $PSScriptRoot
$ThunderDownload = "C:\" + [string]([char]0x8FC5) + [string]([char]0x96F7) + [string]([char]0x4E0B) + [string]([char]0x8F7D)
if ([string]::IsNullOrWhiteSpace($DetTar)) {
    $DetTar = Join-Path $ThunderDownload "PP-OCRv5_server_det_infer.tar"
}
if ([string]::IsNullOrWhiteSpace($RecTar)) {
    $RecTar = Join-Path $ThunderDownload "PP-OCRv5_server_rec_infer.tar"
}
$PaddleDir = Join-Path $Root "models\paddle"
$OnnxDir = Join-Path $Root "models\onnx"
$DetPaddleDir = Join-Path $PaddleDir "PP-OCRv5_server_det_infer"
$RecPaddleDir = Join-Path $PaddleDir "PP-OCRv5_server_rec_infer"
$DetOnnxDir = Join-Path $OnnxDir "PP-OCRv5_server_det"
$RecOnnxDir = Join-Path $OnnxDir "PP-OCRv5_server_rec"

New-Item -ItemType Directory -Force -Path $PaddleDir, $OnnxDir | Out-Null

if (!(Test-Path $DetTar)) { throw "Detection tar not found: $DetTar" }
if (!(Test-Path $RecTar)) { throw "Recognition tar not found: $RecTar" }

if (!(Test-Path $DetPaddleDir)) {
    Invoke-Checked "tar" @("-xf", $DetTar, "-C", $PaddleDir)
}
if (!(Test-Path $RecPaddleDir)) {
    Invoke-Checked "tar" @("-xf", $RecTar, "-C", $PaddleDir)
}

Push-Location $Root
try {
    if (!(Test-Path ".venv")) {
        Invoke-Checked "uv" @("venv", "--python", $Python, "--seed")
    }

    Invoke-Checked "uv" @("pip", "install", "pip")
    Invoke-Checked "uv" @("pip", "install", "paddlepaddle==3.3.1", "-i", "https://www.paddlepaddle.org.cn/packages/stable/cpu/")
    Invoke-Checked "uv" @("pip", "install", "paddlex[ocr]")
    Invoke-Checked "uv" @("pip", "install", "paddle2onnx==2.1.0", "onnx==1.17.0", "onnxoptimizer==0.3.13", "polygraphy")

    $PaddleX = Join-Path $Root ".venv\Scripts\paddlex.exe"
    $VenvScripts = Join-Path $Root ".venv\Scripts"
    if (!(Test-Path $PaddleX)) { throw "paddlex.exe not found after install: $PaddleX" }
    if ($env:Path -notlike "*$VenvScripts*") {
        $env:Path = "$VenvScripts;$env:Path"
    }
    $SitePackages = Join-Path $Root ".venv\Lib\site-packages"
    foreach ($dllDir in @(
        (Join-Path $SitePackages "paddle\base"),
        (Join-Path $SitePackages "paddle\libs")
    )) {
        if ((Test-Path $dllDir) -and $env:Path -notlike "*$dllDir*") {
            $env:Path = "$dllDir;$env:Path"
        }
    }

    New-Item -ItemType Directory -Force -Path $DetOnnxDir, $RecOnnxDir | Out-Null

    if ($UseModelScopeOnnx -and !$ConvertLocalPaddle) {
        $DownloadScript = @"
from modelscope import snapshot_download
from pathlib import Path
import shutil

root = Path(r"$Root")
cache = root / "models" / "modelscope"
pairs = [
    ("Liyulingyue/PP-OCRv5_server_det-ONNX", root / "models" / "onnx" / "PP-OCRv5_server_det"),
    ("Liyulingyue/PP-OCRv5_server_rec-ONNX", root / "models" / "onnx" / "PP-OCRv5_server_rec"),
]
for model_id, out_dir in pairs:
    src = Path(snapshot_download(model_id, cache_dir=str(cache)))
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "inference.onnx", out_dir / "inference.onnx")
    shutil.copy2(src / "inference.yml", out_dir / "inference.yml")
    print(f"ready: {out_dir}")
"@
        $DownloadScript | & (Join-Path $Root ".venv\Scripts\python.exe") -
        if ($LASTEXITCODE -ne 0) {
            throw "ModelScope ONNX download failed"
        }
    } else {
        Invoke-Checked $PaddleX @("--install", "paddle2onnx")
        Invoke-Checked $PaddleX @("--paddle2onnx", "--paddle_model_dir", $DetPaddleDir, "--onnx_model_dir", $DetOnnxDir, "--opset_version", "7")
        Invoke-Checked $PaddleX @("--paddle2onnx", "--paddle_model_dir", $RecPaddleDir, "--onnx_model_dir", $RecOnnxDir, "--opset_version", "7")
    }

    foreach ($dir in @($DetOnnxDir, $RecOnnxDir)) {
        if (!(Test-Path (Join-Path $dir "inference.onnx"))) {
            throw "Missing converted model: $(Join-Path $dir 'inference.onnx')"
        }
        if (!(Test-Path (Join-Path $dir "inference.yml"))) {
            $src = if ($dir -eq $DetOnnxDir) { Join-Path $DetPaddleDir "inference.yml" } else { Join-Path $RecPaddleDir "inference.yml" }
            Copy-Item $src (Join-Path $dir "inference.yml") -Force
        }
    }

    Write-Host "Models are ready under $OnnxDir"
}
finally {
    Pop-Location
}
