param(
    [switch]$Rebuild
)

$ErrorActionPreference = "Stop"

$repoRoot = $PSScriptRoot
$modelsDir = Join-Path $repoRoot "models"
$exePath = Join-Path $repoRoot "target\release\llama-rs-cuda.exe"

if (-not (Test-Path $modelsDir)) {
    Write-Error "Models directory not found: $modelsDir"
    exit 1
}

$hasNvcc = $null -ne (Get-Command nvcc -ErrorAction SilentlyContinue) -or (
    -not [string]::IsNullOrWhiteSpace($env:CUDA_PATH) -and
    (Test-Path (Join-Path $env:CUDA_PATH "bin\nvcc.exe"))
)

function Initialize-MsvcEnv {
    if ($null -ne (Get-Command cl.exe -ErrorAction SilentlyContinue) -and
        $null -ne (Get-Command lib.exe -ErrorAction SilentlyContinue)) {
        return
    }

    $vcvars = $null
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $installPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        if ($installPath) {
            $candidate = Join-Path $installPath "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $candidate) { $vcvars = $candidate }
        }
    }

    if (-not $vcvars) {
        $candidates = @(
            "$env:ProgramFiles\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
            "$env:ProgramFiles\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
            "$env:ProgramFiles\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
            "$env:ProgramFiles\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
            "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
            "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
            "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat"
        )
        $vcvars = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    }

    if (-not $vcvars) {
        Write-Error "cl.exe/lib.exe not in PATH and vcvars64.bat was not found. Run from a Developer PowerShell for VS."
        exit 1
    }

    Write-Host "Initializing MSVC environment from $vcvars..." -ForegroundColor DarkGray
    $envLines = cmd /c "`"$vcvars`" >nul 2>&1 && set"
    foreach ($line in $envLines) {
        if ($line -match '^([^=]+)=(.*)$') {
            [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
        }
    }
}

$needsBuild = $Rebuild -or (-not (Test-Path $exePath))
if (-not $needsBuild) {
    $exeTime = (Get-Item $exePath).LastWriteTimeUtc
    $sourceFiles = @(
        (Get-Item (Join-Path $repoRoot "Cargo.toml")),
        (Get-Item (Join-Path $repoRoot "build.rs"))
    ) + @(Get-ChildItem -Path (Join-Path $repoRoot "src") -Recurse -File) +
        @(Get-ChildItem -Path (Join-Path $repoRoot "cuda") -Recurse -File -ErrorAction SilentlyContinue)
    if ($sourceFiles | Where-Object { $_.LastWriteTimeUtc -gt $exeTime }) {
        $needsBuild = $true
    }
}

if ($needsBuild) {
    if ($hasNvcc) {
        Initialize-MsvcEnv
    }
    $buildArgs = @("build", "--release")
    if ($hasNvcc) {
        $buildArgs += @("--features", "cuda")
    }
    Write-Host "Setting up llama-rs-cuda.exe: cargo $($buildArgs -join ' ')" -ForegroundColor Cyan
    Push-Location $repoRoot
    try {
        & cargo @buildArgs
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    } finally {
        Pop-Location
    }
    Write-Host "Built $exePath`n" -ForegroundColor Green
}

$models = @(Get-ChildItem -Path $modelsDir -Filter "*.gguf" -File | Sort-Object Name)
if ($models.Count -eq 0) {
    Write-Host "No .gguf files found in $modelsDir" -ForegroundColor Yellow
    Write-Host "Place a .gguf model file in models\ and run this script again."
    exit 1
}

Write-Host "`nAvailable models in models\:`n" -ForegroundColor Cyan
for ($i = 0; $i -lt $models.Count; $i++) {
    $m = $models[$i]
    $sizeMb = [math]::Round($m.Length / 1MB, 1)
    Write-Host ("  [{0}] {1} ({2} MB)" -f ($i + 1), $m.Name, $sizeMb)
}
Write-Host ""

$selection = $null
while ($null -eq $selection) {
    $raw = Read-Host "Select a model [1-$($models.Count)] (default: 1)"
    if ([string]::IsNullOrWhiteSpace($raw)) {
        $selection = 1
        break
    }
    $parsed = 0
    if ([int]::TryParse($raw, [ref]$parsed) -and $parsed -ge 1 -and $parsed -le $models.Count) {
        $selection = $parsed
    } else {
        Write-Host "Please enter a number between 1 and $($models.Count)." -ForegroundColor Red
    }
}

$chosen = $models[$selection - 1]
$relModelPath = Join-Path "models" $chosen.Name

$defaultNgl = if ($hasNvcc) { 20 } else { 0 }
$nglInput = Read-Host "GPU layers --ngl (default: $defaultNgl)"
if ([string]::IsNullOrWhiteSpace($nglInput)) {
    $ngl = $defaultNgl
} elseif (-not [int]::TryParse($nglInput, [ref]$null) -or [int]$nglInput -lt 0) {
    Write-Error "Invalid --ngl value: $nglInput"
    exit 1
} else {
    $ngl = [int]$nglInput
}

$modeInput = Read-Host "Mode: [1] Interactive CLI (default), [2] HTTP server for OpenClaw"
if ($modeInput -eq "2") {
    $portInput = Read-Host "Server port (default: 8080)"
    $port = if ([string]::IsNullOrWhiteSpace($portInput)) { 8080 } else { [int]$portInput }
    $exeArgs = @(
        "-m", $relModelPath,
        "--ngl", "$ngl",
        "--serve", "$port"
    )
} else {
    $exeArgs = @(
        "-m", $relModelPath,
        "--ngl", "$ngl",
        "-i"
    )
}

Write-Host "`nStarting CLI: $exePath $($exeArgs -join ' ')" -ForegroundColor Green
Write-Host "Tip: Next time you can also run the exe directly without this script.`n" -ForegroundColor DarkGray

Push-Location $repoRoot
try {
    & $exePath @exeArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
