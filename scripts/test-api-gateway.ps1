[CmdletBinding()]
param(
    [switch]$SkipBuild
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

if ($SkipBuild) {
    Invoke-CheckedCommand -FilePath "docker" -Arguments @(
        "compose", "-f", "docker-compose.services.yml", "up", "-d", "api-gateway"
    )
}
else {
    Invoke-CheckedCommand -FilePath "docker" -Arguments @(
        "compose", "-f", "docker-compose.services.yml", "up", "-d", "--build", "api-gateway"
    )
}

Invoke-CheckedCommand -FilePath "docker" -Arguments @(
    "compose",
    "-f",
    "docker-compose.services.yml",
    "exec",
    "-T",
    "api-gateway",
    "python",
    "-m",
    "pytest",
    "services/api_gateway/tests"
)
