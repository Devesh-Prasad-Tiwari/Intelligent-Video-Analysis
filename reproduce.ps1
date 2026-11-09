<#
.SYNOPSIS
    reproduce.ps1 - Automated End-to-End Reproduction Script for SIH26187
.DESCRIPTION
    Executes all pipeline stages sequentially, validates exit codes,
    measures execution duration per stage, and reports final status.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\reproduce.ps1
#>

$ErrorActionPreference = "Stop"
$TotalStopwatch = [System.Diagnostics.Stopwatch]::StartNew()

function Run-Stage {
    param (
        [string]$StageName,
        [string]$Command
    )

    Write-Host "`n=================================================================" -ForegroundColor Cyan
    Write-Host " [RUNNING] $StageName" -ForegroundColor Yellow
    Write-Host " Command : $Command" -ForegroundColor DarkGray
    Write-Host "=================================================================" -ForegroundColor Cyan

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    Invoke-Expression $Command
    $exitCode = $LASTEXITCODE
    $sw.Stop()

    if ($exitCode -ne 0) {
        Write-Host "`n[ERROR] $StageName failed with exit code $exitCode!" -ForegroundColor Red
        exit $exitCode
    } else {
        Write-Host "`n[SUCCESS] $StageName completed in $($sw.Elapsed.TotalSeconds.ToString('F1')) seconds." -ForegroundColor Green
    }
}

Write-Host "`n=================================================================" -ForegroundColor Magenta
Write-Host " SIH26187: Unsupervised CCTV Activity Discovery Reproduction" -ForegroundColor Magenta
Write-Host " Host: $env:COMPUTERNAME | Time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor Magenta
Write-Host "=================================================================" -ForegroundColor Magenta

# Check Python environment
$pyVersion = python --version 2>&1
Write-Host "Active Python: $pyVersion" -ForegroundColor Cyan

# Stage 1: Build Manifest & Segments
Run-Stage "Stage 1: Manifest & Segments Loader" "python -m data.loader"

# Stage 2: Motion Energy Baseline
Run-Stage "Stage 2: Motion Energy Extraction" "python -m features.motion_energy"

# Stage 3a: Optical Flow (skip if already cached unless forced)
Run-Stage "Stage 3a: Optical Flow Histograms" "python -m features.optical_flow"

# Stage 3b: Visual Embeddings (CLIP ViT-B/32)
Run-Stage "Stage 3b: Visual Embeddings" "python -m features.embeddings"

# Stage 4: Clustering Grid Search & Model Evaluation
Run-Stage "Stage 4: Clustering Grid Search & Models" "python -m eval.evaluate"

# Stage 10: Model Unification (models/v1e)
Run-Stage "Stage 10: Model Unification (models/v1e)" "python eval/stage10_unify.py"

# Stage 4f: Live Stream Evaluation
Run-Stage "Stage 4f: Motion Alert Formal Evaluation" "python eval/stage4f_eval.py"

# Stage 4g: Random Control & Ratio Evaluation
Run-Stage "Stage 4g: Random Control & Rate Ratios" "python eval/stage4g_eval.py"

# Unit Tests
Run-Stage "Unit Tests (Pytest)" "python -m pytest"

$TotalStopwatch.Stop()
Write-Host "`n=================================================================" -ForegroundColor Green
Write-Host " [COMPLETE] Full reproduction pipeline finished successfully!" -ForegroundColor Green
Write-Host " Total elapsed time: $($TotalStopwatch.Elapsed.TotalMinutes.ToString('F2')) minutes." -ForegroundColor Green
Write-Host "=================================================================`n" -ForegroundColor Green

