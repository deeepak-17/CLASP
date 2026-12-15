# Rank-sweep quality runs: one federated round (6 clients train + aggregate + compose + eval) per point.
# Usage: powershell -Command "& '<path>\run_points.ps1' -Ranks 4,8 -Seed 0"
#   (not -File: with -File, "4,8" is parsed as the single int 48)
# Resumable: a client whose adapter already exists is skipped; a point with a round manifest is skipped.
param(
    [int[]]$Ranks = @(4, 8),
    [int]$Seed = 0
)
$ErrorActionPreference = "Stop"
function Invoke-Step([string]$StepLog, [string[]]$PyArgs) {
    # Separate stdout/stderr files per step: PS 5.1 aborts on redirected native stderr.
    $q = $PyArgs | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }
    $p = Start-Process -FilePath $Py -ArgumentList $q -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput "$StepLog.out.txt" -RedirectStandardError "$StepLog.err.txt"
    return $p.ExitCode
}
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$Py = "$Repo\.venv\Scripts\python.exe"
$Edge = "$Repo\services\edge"
$Clients = @("web/client-flask", "web/client-requests", "web/client-werkzeug",
             "scientific/client-numpy", "scientific/client-pandas", "scientific/client-scikit-learn")

Set-Location $Edge
foreach ($r in $Ranks) {
    $Out = "$PSScriptRoot\results\r${r}_seed${Seed}"
    New-Item -ItemType Directory -Force "$Out\adapters" | Out-Null
    $Log = "$Out\run.log"
    if (Test-Path "$Out\round\round_manifest.json") { "[$(Get-Date -Format s)] r=$r seed=$Seed already done" | Add-Content $Log; continue }
    "[$(Get-Date -Format s)] START r=$r seed=$Seed" | Add-Content $Log
    foreach ($c in $Clients) {
        $name = Split-Path $c -Leaf
        if (Test-Path "$Out\adapters\$name\adapter\adapter_config.json") { "[$(Get-Date -Format s)] skip $name (exists)" | Add-Content $Log; continue }
        "[$(Get-Date -Format s)] train $name" | Add-Content $Log
        $code = Invoke-Step "$Out\train_$name" @("-m", "edge.train_client", "--client", $c, "--budget-plan", "budget_plan.json",
            "--lr", "1e-3", "--rank", "$r", "--seed", "$Seed", "--out-dir", "$Out\adapters")
        if ($code -ne 0) { "[$(Get-Date -Format s)] FAILED train $name (exit $code)" | Add-Content $Log; exit 1 }
    }
    "[$(Get-Date -Format s)] round r=$r" | Add-Content $Log
    $code = Invoke-Step "$Out\round" @("-m", "edge.round", "--adapters", "$Out\adapters", "--rank", "$r", "--seed", "$Seed",
        "--alpha-grid", "0", "0.25", "0.5", "1.0", "--out", "$Out\round")
    if ($code -ne 0) { "[$(Get-Date -Format s)] FAILED round (exit $code)" | Add-Content $Log; exit 1 }
    "[$(Get-Date -Format s)] DONE r=$r seed=$Seed" | Add-Content $Log
}
