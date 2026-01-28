# Import configs, submission materials, reference spreadsheets, and presentation assets.
param(
    [string]$SourceDir = "$env:USERPROFILE\Downloads",
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot)
)

function Get-DestSubdir {
    param([string]$FileName, [string]$Extension)
    switch -Regex ($Extension.ToLower()) {
        '^\.json$' { return 'config' }
        '^\.(pdf|mp4)$' {
            if ($FileName -match 'Midterm|Semifinal|InvestIQ|WGHS|Investment Competition') { return 'submission' }
            return 'submission'
        }
        '^\.xlsx$' { return 'reference' }
        '^\.(png|jpg|jpeg)$' { return 'assets' }
        default { return 'misc' }
    }
}

$files = @(
    'portfolio_config.json','portfolio_config_old.json','portfolio_config_old_2.json','mc_config.json',
    'Midterm Report.pdf','25-26-Semifinalists---Next-Steps-FINAL.pdf',
    'InvestIQ - WGHS Investment Competition Semifinals Submission (Group 2) - InvestIQ (1080p, h264).mp4',
    'WSP-Dividend-Growth-Model_vF.xlsx','Bloomberg-Practice-Template.xlsx','Bloomberg-Practice-Template (1).xlsx',
    'CFI-DCF-Model.xlsx','DCF-Valuation-Compact-Complete.xlsx','DCF Model.xlsx',
    'image2_-_6_trends_0.png',
    'istockphoto-1355324434-612x612.jpg','istockphoto-1355324434-612x612-removebg-preview.png',
    'istockphoto-1148705812-612x612.jpg','istockphoto-1148705812-612x612-removebg-preview.png'
) | ForEach-Object {
    $path = Join-Path $SourceDir $_
    if (Test-Path -LiteralPath $path) { Get-Item -LiteralPath $path } else { Write-Warning "Not found: $_" }
} | Where-Object { $_ }

$groups = $files | Group-Object { $_.CreationTime.Date }
foreach ($group in ($groups | Sort-Object { [datetime]$_.Name })) {
    $dateLabel = ([datetime]$group.Name).ToString('yyyy-MM-dd')
    $added = @()
    foreach ($file in ($group.Group | Sort-Object CreationTime)) {
        $subdir = Get-DestSubdir -FileName $file.Name -Extension $file.Extension
        $destDir = Join-Path $RepoRoot $subdir
        New-Item -ItemType Directory -Force -Path $destDir | Out-Null
        Copy-Item -LiteralPath $file.FullName -Destination (Join-Path $destDir $file.Name) -Force
        $added += "$subdir/$($file.Name)"
    }
    $latest = ($group.Group | Sort-Object CreationTime -Descending | Select-Object -First 1).CreationTime
    $env:GIT_AUTHOR_DATE = $latest.ToString('yyyy-MM-dd HH:mm:ss')
    $env:GIT_COMMITTER_DATE = $env:GIT_AUTHOR_DATE
    Push-Location $RepoRoot
    git add config/ submission/ reference/ assets/ 2>$null
    $msg = "Add configs, submission materials, and assets ($dateLabel)`n`nFiles:`n" + (($added | ForEach-Object { "- $_" }) -join "`n")
    git commit -m $msg
    Pop-Location
    Write-Host "Committed $dateLabel ($($added.Count) files)"
}
