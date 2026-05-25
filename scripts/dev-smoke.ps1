[CmdletBinding()]
param(
    [switch]$SkipBuild,
    [switch]$WithAgents,
    [switch]$SkipFrontend,
    [switch]$RunGatewayTests,
    [int]$FrontendPort = 3000,
    [int]$FallbackFrontendPort = 3002
)

$ErrorActionPreference = "Stop"
$utf8NoBom = New-Object System.Text.UTF8Encoding $false
[Console]::OutputEncoding = $utf8NoBom
$OutputEncoding = $utf8NoBom

$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

function Invoke-CheckedCommand {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments
    )

    Write-Host "> $FilePath $($Arguments -join ' ')"
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $FilePath $($Arguments -join ' ')"
    }
}

function Invoke-Step {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Name,
        [Parameter(Mandatory = $true)]
        [scriptblock]$Script
    )

    Write-Host ""
    Write-Host "==> $Name"
    & $Script
}

function Test-PortInUse {
    param([Parameter(Mandatory = $true)][int]$Port)

    return [bool](Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
}

function Test-HttpOk {
    param([Parameter(Mandatory = $true)][string]$Url)

    try {
        $response = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 10
        return ($response.StatusCode -ge 200 -and $response.StatusCode -lt 300)
    }
    catch {
        return $false
    }
}

function Wait-HttpOk {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Url,
        [int]$TimeoutSec = 120
    )

    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    do {
        if (Test-HttpOk -Url $Url) {
            Write-Host "[OK] $Url"
            return
        }
        Start-Sleep -Seconds 3
    } while ((Get-Date) -lt $deadline)

    throw "Timed out waiting for $Url"
}

function Assert-Endpoint {
    param([Parameter(Mandatory = $true)][string]$Url)

    $response = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 20
    if ($response.StatusCode -lt 200 -or $response.StatusCode -ge 300) {
        throw "Unexpected status $($response.StatusCode) for $Url"
    }
    Write-Host "[OK] $($response.StatusCode) $Url"
}

function Test-FrontendProxy {
    param([Parameter(Mandatory = $true)][int]$Port)

    return Test-HttpOk -Url "http://localhost:$Port/api/system/info"
}

Invoke-Step "Start Docker infrastructure" {
    Invoke-CheckedCommand -FilePath "docker" -Arguments @(
        "compose", "-f", "docker-compose.infra.yml", "up", "-d"
    )
}

Invoke-Step "Start core services" {
    $arguments = @("compose", "-f", "docker-compose.services.yml", "up", "-d")
    if (-not $SkipBuild) {
        $arguments += "--build"
    }
    Invoke-CheckedCommand -FilePath "docker" -Arguments $arguments
}

if ($WithAgents) {
    Invoke-Step "Start specialized agents" {
        $arguments = @("compose", "-f", "docker-compose.agents.yml", "up", "-d")
        if (-not $SkipBuild) {
            $arguments += "--build"
        }
        Invoke-CheckedCommand -FilePath "docker" -Arguments $arguments
    }
}

Invoke-Step "Wait for API Gateway" {
    Wait-HttpOk -Url "http://localhost:8000/health" -TimeoutSec 180
}

Invoke-Step "Check Gateway compatibility endpoints" {
    @(
        "http://localhost:8000/api/system/info",
        "http://localhost:8000/api/memory/stats",
        "http://localhost:8000/api/mcp/tools",
        "http://localhost:8000/api/a2a/agents",
        "http://localhost:8000/api/monitoring/stats",
        "http://localhost:8000/api/rag/stats",
        "http://localhost:8000/api/rag/health",
        "http://localhost:8000/api/llm/providers"
    ) | ForEach-Object { Assert-Endpoint -Url $_ }
}

if ($RunGatewayTests) {
    Invoke-Step "Run API Gateway route tests" {
        Invoke-CheckedCommand -FilePath "powershell" -Arguments @(
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            ".\scripts\test-api-gateway.ps1",
            "-SkipBuild"
        )
    }
}

if (-not $SkipFrontend) {
    Invoke-Step "Start or reuse frontend dev server" {
        $selectedPort = $FrontendPort
        if (Test-PortInUse -Port $selectedPort) {
            if (Test-FrontendProxy -Port $selectedPort) {
                Write-Host "[OK] Reusing frontend on http://localhost:$selectedPort"
            }
            else {
                Write-Warning "Port $selectedPort is occupied but does not look like this frontend. Trying $FallbackFrontendPort."
                $selectedPort = $FallbackFrontendPort
            }
        }

        if (Test-PortInUse -Port $selectedPort) {
            if (-not (Test-FrontendProxy -Port $selectedPort)) {
                throw "Port $selectedPort is occupied and the frontend proxy check failed."
            }
            Write-Host "[OK] Reusing frontend on http://localhost:$selectedPort"
        }
        else {
            $frontendDir = Join-Path $Root "frontend"
            $process = Start-Process `
                -FilePath "npm.cmd" `
                -ArgumentList @("run", "dev", "--", "--host", "0.0.0.0", "--port", "$selectedPort", "--strictPort") `
                -WorkingDirectory $frontendDir `
                -WindowStyle Hidden `
                -PassThru
            Write-Host "Started frontend dev server process $($process.Id) on http://localhost:$selectedPort"
            Wait-HttpOk -Url "http://localhost:$selectedPort" -TimeoutSec 60
        }

        Assert-Endpoint -Url "http://localhost:$selectedPort/api/system/info"
        Write-Host "Frontend URL: http://localhost:$selectedPort"
    }
}

Write-Host ""
Write-Host "Dev smoke completed."
