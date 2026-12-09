param(
    [Parameter(Mandatory = $true)][string]$Url,
    [Parameter(Mandatory = $true)][string]$OutFile,
    [int]$MaxRetries = 50
)

$ErrorActionPreference = "Stop"

$outDir = Split-Path -Parent $OutFile
if ($outDir -and -not (Test-Path $outDir)) {
    New-Item -ItemType Directory -Force -Path $outDir | Out-Null
}

$resolvedOut = [System.IO.Path]::GetFullPath($OutFile)
$lockFile = "$resolvedOut.lock"

if (Test-Path $lockFile) {
    $existingPid = (Get-Content $lockFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($existingPid -match '^\d+$') {
        $proc = Get-Process -Id ([int]$existingPid) -ErrorAction SilentlyContinue
        if ($proc) {
            throw "Download already in progress for $resolvedOut (PID $existingPid, lock: $lockFile)"
        }
    } else {
        throw "Lockfile exists for $resolvedOut ($lockFile); remove it if no download is running."
    }
}

function Get-RemoteSize {
    param([string]$TargetUrl)
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $headers = & curl.exe -sIL --connect-timeout 20 $TargetUrl 2>$null
        $lengths = @($headers | Select-String -Pattern '(?i)^content-length:\s*(\d+)')
        if ($lengths.Count -gt 0) {
            return [int64]$lengths[-1].Matches[0].Groups[1].Value
        }
    } catch {
    } finally {
        $ErrorActionPreference = $prevEap
    }
    return [int64]-1
}

try {
    Set-Content -Path $lockFile -Value $PID -Encoding ascii

    $expectedSize = Get-RemoteSize -TargetUrl $Url
    $fileName = Split-Path -Leaf $resolvedOut
    if ($expectedSize -gt 0) {
        $expectedMB = [math]::Round($expectedSize / 1MB, 1)
        Write-Host "[$fileName] Expected size: $expectedMB MB ($expectedSize bytes)"
    } else {
        Write-Host "[$fileName] Expected size: unknown (proceeding with curl -C -)"
    }

    for ($attempt = 1; $attempt -le $MaxRetries; $attempt++) {
        if (Test-Path $resolvedOut) {
            $currentSize = (Get-Item $resolvedOut).Length
            if ($expectedSize -gt 0 -and $currentSize -eq $expectedSize) {
                Write-Host "[$fileName] Already complete ($currentSize bytes)."
                exit 0
            }
            if ($expectedSize -gt 0 -and $currentSize -gt $expectedSize) {
                throw "[$fileName] Local file ($currentSize bytes) exceeds remote Content-Length ($expectedSize bytes). Delete and retry."
            }
        }

        Write-Host "[$fileName] Attempt $attempt/$MaxRetries..."
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            & curl.exe -fL -C - --connect-timeout 30 --speed-limit 10000 --speed-time 60 --no-progress-meter -o $resolvedOut $Url
            $rc = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $prevEap
        }

        $actualSize = if (Test-Path $resolvedOut) { (Get-Item $resolvedOut).Length } else { 0 }
        if ($rc -eq 0) {
            if ($expectedSize -le 0 -or $actualSize -eq $expectedSize) {
                $actualMB = [math]::Round($actualSize / 1MB, 1)
                Write-Host "[$fileName] Download complete: $actualMB MB ($actualSize bytes)."
                exit 0
            }
            Write-Host "[$fileName] curl exited 0 at $actualSize / $expectedSize bytes; resuming..."
        } else {
            Write-Host "[$fileName] curl exited $rc at $actualSize bytes; retrying in 3s..."
        }
        Start-Sleep -Seconds 3
    }

    throw "[$fileName] Failed to complete download after $MaxRetries attempts."
}
finally {
    if (Test-Path $lockFile) {
        Remove-Item $lockFile -Force -ErrorAction SilentlyContinue
    }
}
