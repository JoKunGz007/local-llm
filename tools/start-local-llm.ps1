<#
.SYNOPSIS
  Start the local PolyStrata LLM server (daily driver, Qwen4 or Gemma 4) on sm_86.

.DESCRIPTION
  Writes a PolyStrata serve.server config JSON (UTF-8 without BOM) for the selected
  preset, sets the preset's STRATA_* environment variables, prepends the CUDA 13 lib
  directories to PATH, and launches `serve.server` from bin\polystrata-src\terminal.

  -DryRun validates every required path, prints one JSON object
  {preset, exe, config_path, env, server_cmd, config} to stdout, writes no files,
  starts no process and mutates no environment.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File tools\start-local-llm.ps1
  powershell -NoProfile -ExecutionPolicy Bypass -File tools\start-local-llm.ps1 -Preset gemma4 -Port 18082
  powershell -NoProfile -ExecutionPolicy Bypass -File tools\start-local-llm.ps1 -Preset qwen4 -DryRun
#>
param(
    [ValidateSet('qwen4', 'qwen4-fast', 'gemma4')]
    [string]$Preset = 'qwen4',

    [string]$BindHost = '127.0.0.1',

    [ValidateRange(1, 65535)]
    [int]$Port = 18080,

    [ValidateRange(4096, 262144)]
    [int]$Ctx = 32768,

    [switch]$NoReasoning,

    [int]$ReasoningBudget = -1,

    [switch]$Mcp,

    [string]$McpConfig = '',

    [switch]$Open,

    [string]$ConfigOut = '',

    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'

function Fail([string]$Message) {
    [Console]::Error.WriteLine("error: $Message")
    exit 2
}

function Require-File([string]$Path, [string]$Label) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        Fail "missing file ($Label): '$Path'"
    }
    return (Resolve-Path -LiteralPath $Path).ProviderPath
}

function Require-Dir([string]$Path, [string]$Label) {
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) {
        Fail "missing directory ($Label): '$Path'"
    }
    return (Resolve-Path -LiteralPath $Path).ProviderPath
}

$Repo = Split-Path -Parent $PSScriptRoot

$Exe = Join-Path $Repo 'bin\polystrata-sm86\strata-poly.exe'
$TermDir = Join-Path $Repo 'bin\polystrata-src\terminal'
$PythonExe = Join-Path $Repo '.venv\polystrata\Scripts\python.exe'
$DefaultMcpConfig = Join-Path $Repo 'tools\grounding-mcp\polystrata-mcp-config.json'

$LibCandidateDirs = @(
    (Join-Path $Repo '.venv\polystrata\Lib\site-packages\nvidia\cu13\bin\x86_64'),
    'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64'
)

if ([string]::IsNullOrWhiteSpace($ConfigOut)) {
    $ConfigOut = Join-Path $Repo ("logs\polystrata-$Preset-$Port.cfg.json")
} elseif ([System.IO.Path]::IsPathRooted($ConfigOut)) {
    $ConfigOut = [System.IO.Path]::GetFullPath($ConfigOut)
} else {
    $ConfigOut = [System.IO.Path]::GetFullPath((Join-Path (Get-Location).ProviderPath $ConfigOut))
}
if ($ConfigOut -match '\.cfg\.json$') {
    $EngineLog = $ConfigOut -replace '\.cfg\.json$', '.engine.log'
} else {
    $EngineLog = "$ConfigOut.engine.log"
}

# --- Presets ---------------------------------------------------------------
$EnvMap = [ordered]@{}
$EngineArgs = @()
$ModelName = ''
$DisplayName = ''
$Arch = ''
$Effort = 'none'
$Budget = 0
$ModelPath = ''
$ProfilePath = ''
$TokenizerPath = ''
$DraftPath = ''

switch ($Preset) {
    'qwen4' {
        $ModelPath = Join-Path $Repo 'models\gguf\Qwen4-35B-A3B-UD-IQ2_XXS\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
        $ProfilePath = Join-Path $Repo 'bin\polystrata-sm86\profiles\qwen4exp-40x256.prof'
        $TokenizerPath = Join-Path $Repo 'packs\polystrata-qwen4-iq2xxs\tokenizer'
        $Arch = 'qwen4exp'
        $ModelName = 'qwen4-35b-a3b-ud-iq2_xxs'
        $DisplayName = 'Qwen4-35B-A3B UD-IQ2_XXS (sm_86 bell0)'
        $EnvMap['STRATA_POLY_BELL'] = '0'
        $EnvMap['STRATA_PLE_THREADS'] = '11'
        $Effort = 'low'
        $Budget = 3072
        $EngineArgs = @(
            '--model', $ModelPath,
            '--max-context', "$Ctx",
            '--expert-profile', $ProfilePath,
            '--kv', 'q8_0',
            '--vram-physical',
            '--vram-pool',
            '--vram-reserve-mib', '384',
            '--ram-experts-mib', '3072',
            '--ple-direct',
            '--prompt-cache', '0',
            '--expert-swaps', '16',
            '--conversation-cache-min-free-mib', '1024'
        )
    }
    'qwen4-fast' {
        $ModelPath = Join-Path $Repo 'models\gguf\Qwen4-35B-A3B-UD-IQ2_XXS\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
        $ProfilePath = Join-Path $Repo 'bin\polystrata-sm86\profiles\qwen4exp-40x256.prof'
        $TokenizerPath = Join-Path $Repo 'packs\polystrata-qwen4-iq2xxs\tokenizer'
        $Arch = 'qwen4exp'
        $ModelName = 'qwen4-35b-a3b-ud-iq2_xxs'
        $DisplayName = 'Qwen4-35B-A3B UD-IQ2_XXS (sm_86 nvfp4)'
        $EnvMap['STRATA_POLY_BELL'] = '0'
        $EnvMap['STRATA_PLE_THREADS'] = '11'
        $Effort = 'none'
        $Budget = 0
        $RamExperts = 3072
        if ($Ctx -lt 65536) { $RamExperts = 4608 }
        $EngineArgs = @(
            '--model', $ModelPath,
            '--max-context', "$Ctx",
            '--expert-profile', $ProfilePath,
            '--kv', 'nvfp4',
            '--vram-physical',
            '--vram-pool',
            '--vram-reserve-mib', '384',
            '--ram-experts-mib', "$RamExperts",
            '--ple-direct',
            '--prompt-cache', '0',
            '--expert-swaps', '16',
            '--conversation-cache-min-free-mib', '1024'
        )
        if ($Ctx -ge 131072) {
            $EngineArgs += @('--kv-block-cache', '4096')
        }
    }
    'gemma4' {
        $ModelPath = Join-Path $Repo 'models\gguf\gemma-4-26B-A4B-it-UD-Q3_K_M\gemma-4-26B-A4B-it-UD-Q3_K_M.gguf'
        $DraftPath = Join-Path $Repo 'models\gguf\gemma-4-26B-A4B-it-UD-Q3_K_M\mtp-gemma-4-26B-A4B-it-Q8_0.gguf'
        $ProfilePath = Join-Path $Repo 'packs\polystrata-gemma4-26b-q3km\gemma4.prof'
        $TokenizerPath = Join-Path $Repo 'packs\polystrata-gemma4-26b-q3km\tokenizer'
        $Arch = 'gemma4'
        $ModelName = 'gemma-4-26b-a4b-it-ud-q3_k_m'
        $DisplayName = 'Gemma 4 26B-A4B UD-Q3_K_M (sm_86 fused)'
        $EnvMap['STRATA_POLY_MOE_FUSED'] = '1'
        $Effort = 'medium'
        $Budget = 3072
        $EngineArgs = @(
            '--model', $ModelPath,
            '--max-context', "$Ctx",
            '--expert-profile', $ProfilePath,
            '--kv', 'int8',
            '--vram-physical',
            '--vram-pool',
            '--vram-reserve-mib', '384',
            '--ram-experts-mib', '5120',
            '--prompt-cache', '0',
            '--draft-model', $DraftPath,
            '--expert-swaps', '32',
            '--conversation-cache-min-free-mib', '1024'
        )
    }
}

if ($NoReasoning -or $ReasoningBudget -eq 0) {
    $Effort = 'none'
    $Budget = 0
} elseif ($ReasoningBudget -gt 0) {
    $Budget = $ReasoningBudget
}

$McpPath = ''
if (-not [string]::IsNullOrWhiteSpace($McpConfig)) {
    $McpPath = $McpConfig
} elseif ($Mcp) {
    $McpPath = $DefaultMcpConfig
}

# --- Validate paths --------------------------------------------------------
$Exe = Require-File $Exe 'exe'
$ModelPath = Require-File $ModelPath 'model'
$ProfilePath = Require-File $ProfilePath 'expert-profile'
$TokenizerPath = Require-Dir $TokenizerPath 'tokenizer'
$TermDir = Require-Dir $TermDir 'terminal-cwd'
$PythonExe = Require-File $PythonExe 'polystrata-python'
if ($DraftPath) {
    $DraftPath = Require-File $DraftPath 'draft-model'
}
if ($McpPath) {
    $McpPath = Require-File $McpPath 'mcp-config'
}

$LibDirs = @()
foreach ($candidate in $LibCandidateDirs) {
    if (Test-Path -LiteralPath $candidate -PathType Container) {
        $LibDirs += (Resolve-Path -LiteralPath $candidate).ProviderPath
    }
}
if ($LibDirs.Count -eq 0) {
    Fail ("missing CUDA 13 lib directory; neither of these exists: " + ($LibCandidateDirs -join '; '))
}

# --- Build config / server command ----------------------------------------
$ConfigObj = [ordered]@{
    exe                     = $Exe
    args                    = @($EngineArgs)
    cwd                     = $TermDir
    tokenizer               = $TokenizerPath
    model_name              = $ModelName
    display_name            = $DisplayName
    arch                    = $Arch
    log                     = $EngineLog
    lib_dirs                = @($LibDirs)
    port                    = $Port
    reasoning_effort        = $Effort
    reasoning_budget_tokens = $Budget
}

$ServerArgs = @(
    '-m', 'serve.server',
    '--engine', 'strata',
    '--config', $ConfigOut,
    '--host', $BindHost,
    '--port', "$Port"
)
if ($McpPath) {
    $ServerArgs += @('--mcp-config', $McpPath)
}
if ($Open) {
    $ServerArgs += '--open'
}
$ServerCmd = @($PythonExe) + $ServerArgs

if ($DryRun) {
    $Out = [ordered]@{
        preset      = $Preset
        exe         = $Exe
        config_path = $ConfigOut
        env         = $EnvMap
        server_cmd  = @($ServerCmd)
        config      = $ConfigObj
    }
    [Console]::Out.WriteLine(($Out | ConvertTo-Json -Depth 8))
    exit 0
}

# --- Launch ----------------------------------------------------------------
Get-ChildItem Env: | Where-Object { $_.Name -like 'STRATA_*' } | ForEach-Object {
    [Environment]::SetEnvironmentVariable($_.Name, $null, 'Process')
}
foreach ($key in $EnvMap.Keys) {
    [Environment]::SetEnvironmentVariable($key, $EnvMap[$key], 'Process')
}
$env:PATH = (($LibDirs + @($env:PATH)) -join [System.IO.Path]::PathSeparator)

$ConfigDir = Split-Path -Parent $ConfigOut
if ($ConfigDir -and -not (Test-Path -LiteralPath $ConfigDir -PathType Container)) {
    New-Item -ItemType Directory -Path $ConfigDir -Force | Out-Null
}
$ConfigJson = $ConfigObj | ConvertTo-Json -Depth 8
[System.IO.File]::WriteAllText($ConfigOut, $ConfigJson, [System.Text.UTF8Encoding]::new($false))

$EnvSummary = (($EnvMap.Keys | ForEach-Object { "$_=$($EnvMap[$_])" }) -join ' ')
[Console]::Error.WriteLine("[local-llm] preset=$Preset host=$BindHost port=$Port ctx=$Ctx reasoning=$Effort/$Budget")
[Console]::Error.WriteLine("[local-llm] exe=$Exe")
[Console]::Error.WriteLine("[local-llm] config=$ConfigOut engine_log=$EngineLog")
if ($EnvSummary) { [Console]::Error.WriteLine("[local-llm] env=$EnvSummary") }
if ($McpPath) { [Console]::Error.WriteLine("[local-llm] mcp_config=$McpPath") }
[Console]::Error.WriteLine("[local-llm] starting serve.server from $TermDir")

$exitCode = 1
Push-Location -LiteralPath $TermDir
$prevEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
try {
    & $PythonExe @ServerArgs
    if ($null -ne $LASTEXITCODE) { $exitCode = $LASTEXITCODE }
} finally {
    $ErrorActionPreference = $prevEap
    Pop-Location
}
exit $exitCode
