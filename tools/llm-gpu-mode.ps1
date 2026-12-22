<#
.SYNOPSIS
  Move desktop apps off the RTX 3070 while running a local LLM, and back afterwards.

.DESCRIPTION
  In Hybrid mode, apps can still render on the dGPU and hold VRAM there (about 1.3 GB seen on
  2026-12-13). 'on' sets the Windows per-app GPU preference (Settings > Display > Graphics) to
  "Power saving" (the Radeon iGPU) for every app nvidia-smi lists on the dGPU, apart from system
  processes and LLM engines. 'off' restores each preference as it was before. The change applies
  only when an app starts, so the script lists the apps you need to restart. It never closes an app.

  Run it from a normal terminal, not through the Claude app: the app gets its own private copy of
  HKCU, so a change made from there does not reach other apps.

.EXAMPLE
  .\tools\llm-gpu-mode.ps1 status
  .\tools\llm-gpu-mode.ps1 on
  .\tools\llm-gpu-mode.ps1 off
#>
param(
    [Parameter(Position = 0)][ValidateSet('on', 'off', 'status')][string]$Mode = 'status'
)
$ErrorActionPreference = 'Stop'

$Key = 'HKCU:\Software\Microsoft\DirectX\UserGpuPreferences'
$State = Join-Path $PSScriptRoot '..\logs\llm-gpu-mode-state.json'

# Left alone: Windows shell parts (they follow the display) and the LLM engines themselves.
$Skip = @(
    'explorer.exe', 'dwm.exe', 'ShellExperienceHost.exe', 'StartMenuExperienceHost.exe',
    'TextInputHost.exe', 'ApplicationFrameHost.exe', 'ShellHost.exe', 'SearchHost.exe',
    'CrossDeviceResume.exe', 'SystemSettings.exe', 'LockApp.exe',
    'llama-server.exe', 'llama-bench.exe', 'llama-cli.exe', 'amafloat-serve.exe', 'amafloat-run.exe',
    'python.exe', 'pythonw.exe',
    # Claude desktop: owner's rule, never moved or restarted (restarting it ends open sessions).
    'claude.exe'
)

function Test-MsixPackage {
    if (-not ('MsixPkgCheck' -as [type])) {
Add-Type @'
using System;
using System.Runtime.InteropServices;
using System.Text;
public class MsixPkgCheck {
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
    public static extern int GetCurrentPackageFullName(ref uint packageFullNameLength, StringBuilder packageFullName);
}
'@
    }
    [uint32]$len = 0
    $rc = [MsixPkgCheck]::GetCurrentPackageFullName([ref]$len, $null)
    if ($rc -eq 15700) { return $null }
    if ($rc -eq 122 -and $len -gt 0) {
        $sb = New-Object System.Text.StringBuilder ([int]$len)
        if ([MsixPkgCheck]::GetCurrentPackageFullName([ref]$len, $sb) -eq 0) {
            return $sb.ToString()
        }
    }
    return "MSIX/AppContainer (code=$rc)"
}

function Invoke-NvidiaSmi {
    param([string[]]$Arguments = @())
    $exe = Get-Command nvidia-smi -ErrorAction Stop
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $global:LASTEXITCODE = $null
    try {
        $out = & $exe @Arguments 2>&1
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prev
    }
    if ($null -eq $code -or $code -ne 0) {
        $errText = ($out | Out-String).Trim()
        throw "nvidia-smi $($Arguments -join ' ') failed (exit $code): $errText"
    }
    $out | Where-Object { $_ -isnot [System.Management.Automation.ErrorRecord] }
}

function Get-DgpuApps {
    $rows = Invoke-NvidiaSmi -Arguments @('--query-compute-apps=pid,process_name', '--format=csv,noheader')
    # Graphics (C+G) processes appear only in the plain table, so read that too.
    $table = Invoke-NvidiaSmi -Arguments @()
    $pids = @()
    foreach ($r in $rows) { $p = ($r -split ',')[0].Trim(); if ($p -match '^\d+$') { $pids += [int]$p } }
    foreach ($l in $table) { if ($l -match '^\|\s+\d+\s+\S+\s+\S+\s+(\d+)\s+(C|G|C\+G)\s') { $pids += [int]$Matches[1] } }
    $paths = foreach ($p in ($pids | Sort-Object -Unique)) {
        try { (Get-Process -Id $p -ErrorAction Stop).Path } catch { }
    }
    $paths | Where-Object { $_ -and ($Skip -notcontains (Split-Path $_ -Leaf)) } | Sort-Object -Unique
}

function Get-VramUsed {
    (Invoke-NvidiaSmi -Arguments @('--query-gpu=memory.used,memory.total', '--format=csv,noheader')) -join ''
}

function Set-Pref([string]$Path, [string]$Old, [int]$Value) {
    $parts = @()
    if ($Old) { $parts = $Old -split ';' | Where-Object { $_ -and $_ -notmatch '^GpuPreference=' } }
    $parts += "GpuPreference=$Value"
    Set-ItemProperty -Path $Key -Name $Path -Value (($parts -join ';') + ';')
}

$pkg = Test-MsixPackage
if ($pkg) {
    $msg = "Running inside MSIX/AppContainer ($pkg): HKCU writes are virtualized and desync from '$State'. Run from a normal terminal."
    if ($Mode -eq 'status') {
        Write-Warning $msg
    } else {
        throw $msg
    }
}

switch ($Mode) {
    'status' {
        "dGPU VRAM used/total: $(Get-VramUsed)"
        "LLM mode: $(if (Test-Path $State) { 'ON (state file present)' } else { 'off' })"
        'Apps on the dGPU:'
        Get-DgpuApps | ForEach-Object { "  $_" }
    }
    'on' {
        if (Test-Path $State) { throw "Already on. Run 'off' first (state: $State)." }
        $apps = @(Get-DgpuApps)
        $saved = [ordered]@{}
        foreach ($path in $apps) {
            $old = $null
            if (Test-Path $Key) {
                $old = (Get-ItemProperty -Path $Key -Name $path -ErrorAction SilentlyContinue).$path
            }
            $saved[$path] = $old
        }
        New-Item -ItemType Directory -Force -Path (Split-Path $State) | Out-Null
        $saved | ConvertTo-Json | Set-Content -Path $State -Encoding utf8
        if (-not (Test-Path $Key)) { New-Item -Path $Key -Force | Out-Null }
        foreach ($path in $apps) {
            Set-Pref $path $saved[$path] 1
        }
        "Set $($saved.Count) apps to Power saving (iGPU). Restart these to free their VRAM:"
        $saved.Keys | ForEach-Object { "  $(Split-Path $_ -Leaf)" } | Sort-Object -Unique
        "dGPU VRAM used/total now: $(Get-VramUsed)"
    }
    'off' {
        if (-not (Test-Path $State)) { 'Already off: no state file.'; return }
        $saved = Get-Content $State -Raw | ConvertFrom-Json
        $n = 0
        if (Test-Path $Key) {
            foreach ($prop in $saved.PSObject.Properties) {
                if ($null -eq $prop.Value -or $prop.Value -eq '') {
                    Remove-ItemProperty -Path $Key -Name $prop.Name -ErrorAction SilentlyContinue
                } else {
                    Set-ItemProperty -Path $Key -Name $prop.Name -Value $prop.Value
                }
                $n++
            }
        }
        Remove-Item $State
        "Restored the GPU preference of $n apps. They go back to the dGPU when next restarted."
    }
}
