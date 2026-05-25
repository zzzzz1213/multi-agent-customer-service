[CmdletBinding()]
param(
    [string]$KnowledgePath = "services/rag_service/data/knowledge_base/new_energy_customer_service_knowledge.md",
    [string]$EvalPath = "services/rag_service/data/evaluation/new_energy_eval_set.jsonl",
    [string]$OutputPath = "services/rag_service/data/evaluation/resume_benchmark_metrics.json",
    [int]$Requests = 200,
    [int]$TopK = 5
)

$ErrorActionPreference = "Stop"
$utf8NoBom = New-Object System.Text.UTF8Encoding $false
[Console]::OutputEncoding = $utf8NoBom
$OutputEncoding = $utf8NoBom

$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

function Normalize-Text {
    param([AllowNull()][string]$Text)
    if ($null -eq $Text) {
        return ""
    }
    return ($Text.ToLowerInvariant() -replace "\s+", "" -replace "[^\p{L}\p{Nd}]", "")
}

function Get-CharBigrams {
    param([string]$Text)
    $normalized = Normalize-Text $Text
    $items = New-Object System.Collections.Generic.List[string]
    if ($normalized.Length -eq 0) {
        return $items
    }
    if ($normalized.Length -eq 1) {
        $items.Add($normalized)
        return $items
    }
    for ($i = 0; $i -lt ($normalized.Length - 1); $i++) {
        $items.Add($normalized.Substring($i, 2))
    }
    return $items
}

function Get-BigramScore {
    param([string]$Query, [string]$DocumentText)
    $querySet = [System.Collections.Generic.HashSet[string]]::new([string[]](Get-CharBigrams $Query))
    $docSet = [System.Collections.Generic.HashSet[string]]::new([string[]](Get-CharBigrams $DocumentText))
    if ($querySet.Count -eq 0 -or $docSet.Count -eq 0) {
        return 0.0
    }
    $intersection = 0
    foreach ($item in $querySet) {
        if ($docSet.Contains($item)) {
            $intersection++
        }
    }
    return [double]$intersection / [double]$querySet.Count
}

function Import-KnowledgeRows {
    param([string]$Path)
    $rows = New-Object System.Collections.Generic.List[object]
    foreach ($line in Get-Content -Encoding UTF8 $Path) {
        if ($line -notmatch "^\|\s*KB-") {
            continue
        }
        $cells = $line.Trim("|").Split("|") | ForEach-Object { $_.Trim() }
        if ($cells.Count -lt 5) {
            continue
        }
        $keywords = $cells[4].Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ }
        $rows.Add([pscustomobject]@{
            id = $cells[0]
            category = $cells[1]
            title = $cells[2]
            content = $cells[3]
            keywords = @($keywords)
        })
    }
    return $rows
}

function Import-EvalRows {
    param([string]$Path)
    $rows = New-Object System.Collections.Generic.List[object]
    foreach ($line in Get-Content -Encoding UTF8 $Path) {
        if (-not [string]::IsNullOrWhiteSpace($line)) {
            $rows.Add(($line | ConvertFrom-Json))
        }
    }
    return $rows
}

function Get-RetrievalScore {
    param([string]$Query, [object]$Document)
    $queryText = Normalize-Text $Query
    $score = 0.0
    foreach ($keyword in $Document.keywords) {
        $kw = Normalize-Text $keyword
        if ($kw.Length -eq 0) {
            continue
        }
        if ($queryText.Contains($kw)) {
            $score += 12
        }
        elseif ($kw.Length -ge 2) {
            foreach ($part in (Get-CharBigrams $kw)) {
                if ($queryText.Contains($part)) {
                    $score += 1.5
                    break
                }
            }
        }
    }
    $docText = "$($Document.category) $($Document.title) $($Document.content) $($Document.keywords -join ' ')"
    return $score + ((Get-BigramScore -Query $Query -DocumentText $docText) * 10)
}

function Search-Documents {
    param([string]$Query, [object[]]$Documents, [int]$Limit)
    return $Documents |
        ForEach-Object {
            [pscustomobject]@{
                id = $_.id
                score = (Get-RetrievalScore -Query $Query -Document $_)
            }
        } |
        Sort-Object -Property @{ Expression = "score"; Descending = $true }, @{ Expression = "id"; Descending = $false } |
        Select-Object -First $Limit
}

function Get-Percentile {
    param(
        [double[]]$Values,
        [double]$Percentile
    )
    if ($Values.Count -eq 0) {
        return 0.0
    }
    $sorted = @($Values | Sort-Object)
    $index = [math]::Ceiling(($Percentile / 100.0) * $sorted.Count) - 1
    $index = [math]::Max(0, [math]::Min($index, $sorted.Count - 1))
    return [double]$sorted[$index]
}

$documents = @(Import-KnowledgeRows -Path $KnowledgePath)
$evalRows = @(Import-EvalRows -Path $EvalPath)

if ($documents.Count -eq 0) {
    throw "No knowledge rows loaded from $KnowledgePath"
}
if ($evalRows.Count -eq 0) {
    throw "No eval rows loaded from $EvalPath"
}

$latencies = New-Object System.Collections.Generic.List[double]
$success = 0
$fail = 0
$timer = [System.Diagnostics.Stopwatch]::StartNew()

for ($i = 0; $i -lt $Requests; $i++) {
    $sample = $evalRows[$i % $evalRows.Count]
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    try {
        $result = @(Search-Documents -Query $sample.question -Documents $documents -Limit $TopK)
        $sw.Stop()
        if ($result.Count -gt 0) {
            $success++
        }
        else {
            $fail++
        }
        $latencies.Add($sw.Elapsed.TotalMilliseconds)
    }
    catch {
        $sw.Stop()
        $fail++
        $latencies.Add($sw.Elapsed.TotalMilliseconds)
    }
}

$timer.Stop()
$latencyArray = [double[]]$latencies.ToArray()
$avg = if ($latencyArray.Count -gt 0) { ($latencyArray | Measure-Object -Average).Average } else { 0 }
$min = if ($latencyArray.Count -gt 0) { ($latencyArray | Measure-Object -Minimum).Minimum } else { 0 }
$max = if ($latencyArray.Count -gt 0) { ($latencyArray | Measure-Object -Maximum).Maximum } else { 0 }

$metrics = [ordered]@{
    generated_at = (Get-Date).ToString("s")
    note = "Offline local retrieval benchmark for resume metrics; this is not an API Gateway or online production pressure test."
    mode = "offline-local-retrieval"
    requests = $Requests
    success = $success
    failed = $fail
    success_rate = [math]::Round($success / [math]::Max(1, $Requests), 4)
    total_elapsed_ms = [math]::Round($timer.Elapsed.TotalMilliseconds, 2)
    throughput_qps = [math]::Round($Requests / [math]::Max(0.001, $timer.Elapsed.TotalSeconds), 2)
    latency_ms = [ordered]@{
        min = [math]::Round($min, 4)
        avg = [math]::Round($avg, 4)
        p50 = [math]::Round((Get-Percentile -Values $latencyArray -Percentile 50), 4)
        p95 = [math]::Round((Get-Percentile -Values $latencyArray -Percentile 95), 4)
        p99 = [math]::Round((Get-Percentile -Values $latencyArray -Percentile 99), 4)
        max = [math]::Round($max, 4)
    }
    corpus = [ordered]@{
        knowledge_rows = $documents.Count
        eval_samples = $evalRows.Count
        top_k = $TopK
    }
}

$outputDirectory = Split-Path -Parent $OutputPath
if ($outputDirectory -and -not (Test-Path $outputDirectory)) {
    New-Item -ItemType Directory -Path $outputDirectory | Out-Null
}

$metrics | ConvertTo-Json -Depth 6 | Set-Content -Encoding UTF8 $OutputPath

Write-Host "Offline benchmark completed."
Write-Host "Requests: $Requests"
Write-Host "Success rate: $([math]::Round(100 * $metrics.success_rate, 2))%"
Write-Host "Throughput: $($metrics.throughput_qps) qps"
Write-Host "P95 latency: $($metrics.latency_ms.p95) ms"
Write-Host "P99 latency: $($metrics.latency_ms.p99) ms"
Write-Host "Output: $OutputPath"
