<#
.SYNOPSIS
    One-command Windows PowerShell launcher for AlphaShield GRC AI Agent MVP.
.EXAMPLE
    .\start.ps1
    .\start.ps1 --open
    .\start.ps1 --llm ollama --ollama-model qwen3:8b
#>

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $RepoRoot ".venv-test\Scripts\python.exe"
$PythonExe = if (Test-Path $VenvPython) { $VenvPython } else { "python" }

& $PythonExe (Join-Path $RepoRoot "run.py") @args
