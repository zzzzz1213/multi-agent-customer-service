[CmdletBinding()]
param(
    [string]$KnowledgePath = "services/rag_service/data/knowledge_base/new_energy_customer_service_knowledge.md",
    [string]$EvalPath = "services/rag_service/data/evaluation/new_energy_eval_set.jsonl",
    [string]$OutputPath = "services/rag_service/data/evaluation/resume_eval_metrics.json",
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
    param(
        [string]$Query,
        [string]$DocumentText
    )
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

function Get-KeywordScore {
    param(
        [string]$Query,
        [object]$Document
    )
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
            $parts = Get-CharBigrams $kw
            foreach ($part in $parts) {
                if ($queryText.Contains($part)) {
                    $score += 1.5
                    break
                }
            }
        }
    }

    $category = Normalize-Text $Document.category
    if ($category.Length -gt 0 -and $queryText.Contains($category)) {
        $score += 3
    }

    return $score
}

function Get-RetrievalScore {
    param(
        [string]$Query,
        [object]$Document
    )
    $documentText = "$($Document.category) $($Document.title) $($Document.content) $($Document.keywords -join ' ')"
    $keywordScore = Get-KeywordScore -Query $Query -Document $Document
    $bigramScore = Get-BigramScore -Query $Query -DocumentText $documentText
    return $keywordScore + ($bigramScore * 10)
}

function Import-KnowledgeRows {
    param([string]$Path)
    $rows = New-Object System.Collections.Generic.List[object]
    $lines = Get-Content -Encoding UTF8 $Path

    foreach ($line in $lines) {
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
        if ([string]::IsNullOrWhiteSpace($line)) {
            continue
        }
        $rows.Add(($line | ConvertFrom-Json))
    }
    return $rows
}

function Search-Documents {
    param(
        [string]$Query,
        [object[]]$Documents,
        [int]$Limit
    )

    return $Documents |
        ForEach-Object {
            [pscustomobject]@{
                id = $_.id
                category = $_.category
                title = $_.title
                score = [math]::Round((Get-RetrievalScore -Query $Query -Document $_), 4)
            }
        } |
        Sort-Object -Property @{ Expression = "score"; Descending = $true }, @{ Expression = "id"; Descending = $false } |
        Select-Object -First $Limit
}

$documents = @(Import-KnowledgeRows -Path $KnowledgePath)
$evalRows = @(Import-EvalRows -Path $EvalPath)

if ($documents.Count -eq 0) {
    throw "No knowledge rows loaded from $KnowledgePath"
}
if ($evalRows.Count -eq 0) {
    throw "No eval rows loaded from $EvalPath"
}

$top1Hits = 0
$top3Hits = 0
$top5Hits = 0
$routeHits = 0
$keywordCoverageTotal = 0.0
$failures = New-Object System.Collections.Generic.List[object]

foreach ($item in $evalRows) {
    $results = @(Search-Documents -Query $item.question -Documents $documents -Limit ([math]::Max($TopK, 5)))
    $ids = @($results | ForEach-Object { $_.id })
    $expectedId = [string]$item.expected_doc_id

    if ($ids.Count -gt 0 -and $ids[0] -eq $expectedId) {
        $top1Hits++
    }
    if (($ids | Select-Object -First 3) -contains $expectedId) {
        $top3Hits++
    }
    if (($ids | Select-Object -First 5) -contains $expectedId) {
        $top5Hits++
    }
    if ($results.Count -gt 0 -and $results[0].category -eq $item.category) {
        $routeHits++
    }

    $topFiveDocs = @($results | Select-Object -First 5)
    $topFiveDocMap = @{}
    foreach ($doc in $documents) {
        $topFiveDocMap[$doc.id] = $doc
    }
    $topFiveText = Normalize-Text (($topFiveDocs | ForEach-Object {
        $fullDoc = $topFiveDocMap[$_.id]
        "$($fullDoc.title) $($fullDoc.category) $($fullDoc.content) $($fullDoc.keywords -join ' ')"
    }) -join " ")
    $matchedKeywords = 0
    foreach ($keyword in $item.expected_keywords) {
        if ($topFiveText.Contains((Normalize-Text $keyword))) {
            $matchedKeywords++
        }
    }
    $keywordCoverage = 0.0
    if ($item.expected_keywords.Count -gt 0) {
        $keywordCoverage = [double]$matchedKeywords / [double]$item.expected_keywords.Count
    }
    $keywordCoverageTotal += $keywordCoverage

    if (-not (($ids | Select-Object -First 5) -contains $expectedId)) {
        $failures.Add([pscustomobject]@{
            id = $item.id
            question = $item.question
            expected_doc_id = $expectedId
            predicted_top_ids = @($ids | Select-Object -First 5)
        })
    }
}

$total = $evalRows.Count
$categoryCounts = $evalRows | Group-Object -Property category | Sort-Object Name | ForEach-Object {
    [pscustomobject]@{
        category = $_.Name
        count = $_.Count
    }
}

$metrics = [ordered]@{
    generated_at = (Get-Date).ToString("s")
    note = "Offline resume metrics generated from the local synthetic new-energy customer-service corpus; not online production traffic."
    knowledge = [ordered]@{
        document_rows = $documents.Count
        categories = @($documents | Select-Object -ExpandProperty category -Unique).Count
        chunk_policy = "500 characters with 50-character overlap in the RAG service configuration"
        embedding_model = "nomic-embed-text"
        embedding_dimension = 768
    }
    evaluation = [ordered]@{
        sample_count = $total
        category_distribution = @($categoryCounts)
        top1_accuracy = [math]::Round($top1Hits / $total, 4)
        top3_hit_rate = [math]::Round($top3Hits / $total, 4)
        recall_at_5 = [math]::Round($top5Hits / $total, 4)
        routing_accuracy = [math]::Round($routeHits / $total, 4)
        expected_keyword_coverage_at_5 = [math]::Round($keywordCoverageTotal / $total, 4)
        failures = @($failures | Select-Object -First 20)
    }
}

$outputDirectory = Split-Path -Parent $OutputPath
if ($outputDirectory -and -not (Test-Path $outputDirectory)) {
    New-Item -ItemType Directory -Path $outputDirectory | Out-Null
}

$metrics | ConvertTo-Json -Depth 8 | Set-Content -Encoding UTF8 $OutputPath

Write-Host "Offline evaluation completed."
Write-Host "Knowledge rows: $($documents.Count)"
Write-Host "Eval samples: $total"
Write-Host "Top-1 accuracy: $([math]::Round(100 * $metrics.evaluation.top1_accuracy, 2))%"
Write-Host "Top-3 hit rate: $([math]::Round(100 * $metrics.evaluation.top3_hit_rate, 2))%"
Write-Host "Recall@5: $([math]::Round(100 * $metrics.evaluation.recall_at_5, 2))%"
Write-Host "Routing accuracy: $([math]::Round(100 * $metrics.evaluation.routing_accuracy, 2))%"
Write-Host "Output: $OutputPath"
