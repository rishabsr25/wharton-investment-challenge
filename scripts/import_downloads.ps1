# Import Wharton model scripts from Downloads in creation-date order.
param(
    [string]$SourceDir = "$env:USERPROFILE\Downloads",
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),
    [datetime]$Cutoff = [datetime]"2026-02-03 23:59:59"
)

function Get-ModelCategory {
    param([string]$FileName)
    switch -Regex ($FileName) {
        '^(cfm|cfm_)' { return 'cfm' }
        '^(black_litterman|bl\d*\.py$|bl\.py$)' { return 'black_litterman' }
        '^(monte_carlo|mc_)' { return 'monte_carlo' }
        '^volat' { return 'volatility' }
        '^portfolio_optimizer' { return 'portfolio_optimizer' }
        default { return 'shared' }
    }
}

$files = Get-ChildItem -Path $SourceDir -Filter '*.py' -File |
    Where-Object { $_.CreationTime -le $Cutoff } |
    Sort-Object CreationTime

if (-not $files) {
    throw "No Python files found in $SourceDir before $Cutoff"
}

Write-Host "Found $($files.Count) Python files to import."

$groups = $files | Group-Object { $_.CreationTime.Date }

foreach ($group in ($groups | Sort-Object { [datetime]$_.Name })) {
    $date = [datetime]$group.Name
    $dateLabel = $date.ToString('yyyy-MM-dd')
    $added = @()

    foreach ($file in ($group.Group | Sort-Object CreationTime)) {
        $category = Get-ModelCategory -FileName $file.Name
        $destDir = Join-Path $RepoRoot "models\$category"
        New-Item -ItemType Directory -Force -Path $destDir | Out-Null
        $destPath = Join-Path $destDir $file.Name
        Copy-Item -Path $file.FullName -Destination $destPath -Force
        $added += "$category/$($file.Name)"
    }

    $latest = ($group.Group | Sort-Object CreationTime -Descending | Select-Object -First 1).CreationTime
    $env:GIT_AUTHOR_DATE = $latest.ToString('yyyy-MM-dd HH:mm:ss')
    $env:GIT_COMMITTER_DATE = $env:GIT_AUTHOR_DATE

    Push-Location $RepoRoot
    git add models/
    $message = @"
Add model scripts ($dateLabel)

Files:
$(($added | ForEach-Object { "- $_" }) -join "`n")
"@
    git commit -m $message
    Pop-Location

    Write-Host "Committed $dateLabel ($($added.Count) files)"
}

Write-Host "Import complete."
