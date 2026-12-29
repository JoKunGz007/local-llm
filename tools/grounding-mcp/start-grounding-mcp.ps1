<#
.SYNOPSIS
  Start the local-docs grounding MCP server (stdio or streamable HTTP via supergateway),
  or the Kiwix/openzim-mcp offline Wikipedia MCP stack.

.DESCRIPTION
  -Mode local  : runs tools/grounding-mcp/local_docs_mcp.py (stdlib Python 3.11+).
  -Mode kiwix  : runs `uvx openzim-mcp <ZimDir>` against downloaded ZIM files.
  Without -Bridge the MCP server runs on stdio (for an MCP client that launches it).
  With -Bridge:
    -Mode local wraps local_docs_mcp.py in `npx -y supergateway --stdio ... --port <Port>
      --outputTransport streamableHttp`.
    -Mode kiwix uses `openzim-mcp`'s native `--transport http --host 127.0.0.1 --port <Port>`
      (no Node/supergateway needed).
  Both expose http://127.0.0.1:<Port>/mcp for HTTP-only clients (llama-server, Basalt,
  PolyStrata WebUI, etc.).

.EXAMPLE
  # stdio (MCP client launches it directly)
  powershell -NoProfile -ExecutionPolicy Bypass -File tools\grounding-mcp\start-grounding-mcp.ps1 -Mode local -Root .

.EXAMPLE
  # streamable HTTP bridge on port 8765
  powershell -NoProfile -ExecutionPolicy Bypass -File tools\grounding-mcp\start-grounding-mcp.ps1 -Mode local -Root . -Bridge -Port 8765

.EXAMPLE
  # Kiwix Wikipedia offline stack
  powershell -NoProfile -ExecutionPolicy Bypass -File tools\grounding-mcp\start-grounding-mcp.ps1 -Mode kiwix -ZimDir D:\zims -Bridge -Port 8765
#>
param(
    [ValidateSet('local', 'kiwix')]
    [string]$Mode = 'local',

    [string]$Root = '',

    [string]$ZimDir = '',

    [ValidateRange(1, 65535)]
    [int]$Port = 8765,

    [switch]$Bridge
)

$ErrorActionPreference = 'Stop'

function Fail([string]$Message) {
    [Console]::Error.WriteLine("error: $Message")
    exit 2
}

function Quote-ForCmd([string]$Value) {
    if ($Value -match '[\s"&|<>^()]') {
        return '"' + ($Value -replace '"', '\"') + '"'
    }
    return $Value
}

function Find-CommandOrFail([string]$Name, [string]$InstallHint) {
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -eq $cmd) {
        Fail "'$Name' not found on PATH. $InstallHint"
    }
    return $cmd
}

function Start-Bridge([string]$StdioCommand, [int]$BridgePort) {
    $npx = Find-CommandOrFail -Name 'npx' -InstallHint 'Install Node.js (includes npx) to use -Bridge, or run without -Bridge for stdio.'
    $npxPath = $npx.Source
    [Console]::Error.WriteLine("[grounding-mcp] bridging stdio -> http://127.0.0.1:$BridgePort/mcp via supergateway")
    # PowerShell 5.1 passes embedded double quotes in native arguments literally, which
    # breaks node/supergateway argv parsing. Escape them so the child sees the quotes.
    $stdioArg = $StdioCommand
    if ($PSVersionTable.PSVersion.Major -lt 7) {
        $stdioArg = $StdioCommand -replace '"', '\"'
    }
    & $npxPath -y supergateway --stdio $stdioArg --port $BridgePort --outputTransport streamableHttp
    exit $LASTEXITCODE
}

if ($Mode -eq 'local') {
    $serverScript = Join-Path $PSScriptRoot 'local_docs_mcp.py'
    if (-not (Test-Path -LiteralPath $serverScript -PathType Leaf)) {
        Fail "local_docs_mcp.py not found at '$serverScript'."
    }

    if ([string]::IsNullOrWhiteSpace($Root)) {
        # Default to the repository root that contains tools/grounding-mcp.
        $Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    }
    if (-not (Test-Path -LiteralPath $Root -PathType Container)) {
        Fail "Root directory not found: '$Root'."
    }
    $rootPath = (Resolve-Path -LiteralPath $Root).ProviderPath
    $scriptPath = (Resolve-Path -LiteralPath $serverScript).ProviderPath

    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -eq $pythonCmd) {
        $pythonCmd = Get-Command py -ErrorAction SilentlyContinue | Select-Object -First 1
    }
    if ($null -eq $pythonCmd) {
        Fail "'python' (Python 3.11+) not found on PATH."
    }
    $pythonExe = $pythonCmd.Source
    $pyArgs = @($scriptPath, '--root', $rootPath)
    if ($pythonCmd.Name -eq 'py.exe' -or $pythonCmd.Name -eq 'py') {
        $pyArgs = @('-3') + $pyArgs
    }

    if ($Bridge) {
        $stdioCmd = (Quote-ForCmd $pythonExe) + ' ' + (($pyArgs | ForEach-Object { Quote-ForCmd $_ }) -join ' ')
        Start-Bridge -StdioCommand $stdioCmd -BridgePort $Port
    }

    [Console]::Error.WriteLine("[grounding-mcp] starting local-docs MCP (stdio) root=$rootPath")
    & $pythonExe @pyArgs
    exit $LASTEXITCODE
}

if ($Mode -eq 'kiwix') {
    if ([string]::IsNullOrWhiteSpace($ZimDir)) {
        Fail "-ZimDir is required for -Mode kiwix (directory containing .zim files)."
    }
    if (-not (Test-Path -LiteralPath $ZimDir -PathType Container)) {
        Fail "ZimDir directory not found: '$ZimDir'."
    }
    $zimPath = (Resolve-Path -LiteralPath $ZimDir).ProviderPath
    $zims = @(Get-ChildItem -LiteralPath $zimPath -Filter '*.zim' -File -ErrorAction SilentlyContinue)
    if ($zims.Count -eq 0) {
        Fail "No .zim files found in '$zimPath'. Download one first (see tools/grounding-mcp/README.md), e.g. wikipedia_en_top_nopic (~2-4 GB) via fetchbox."
    }

    $uvxCmd = Find-CommandOrFail -Name 'uvx' -InstallHint 'Install uv (https://docs.astral.sh/uv/) to run openzim-mcp, or run `uvx openzim-mcp <zim-dir>` manually.'

    if ($Bridge) {
        [Console]::Error.WriteLine("[grounding-mcp] starting openzim-mcp (native streamable HTTP) http://127.0.0.1:$Port/mcp zimdir=$zimPath ($($zims.Count) ZIM file(s))")
        & $uvxCmd.Source openzim-mcp --transport http --host 127.0.0.1 --port $Port $zimPath
        exit $LASTEXITCODE
    }

    [Console]::Error.WriteLine("[grounding-mcp] starting openzim-mcp (stdio) zimdir=$zimPath ($($zims.Count) ZIM file(s))")
    & $uvxCmd.Source openzim-mcp $zimPath
    exit $LASTEXITCODE
}

Fail "Unsupported -Mode '$Mode'."
