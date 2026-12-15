# Run the remaining rank-sweep points in order, one at a time (one 4 GB GPU).
# Usage: powershell -Command "& '<path>\queue.ps1' -WaitPid <pid of a runner already going>"
# Stops at the first failed point; rerunning resumes (run_points.ps1 skips finished work).
param([int]$WaitPid = 0)
$Runner = "$PSScriptRoot\run_points.ps1"
$Log = "$PSScriptRoot\results\queue.log"
New-Item -ItemType Directory -Force "$PSScriptRoot\results" | Out-Null

if ($WaitPid -gt 0) {
    "[$(Get-Date -Format s)] waiting for PID $WaitPid" | Add-Content $Log
    Wait-Process -Id $WaitPid -ErrorAction SilentlyContinue
}

$Queue = @(
    @{ Ranks = @(4, 8);         Seed = 0 },   # no-op if the first runner finished; resumes it if not
    @{ Ranks = @(16, 32);       Seed = 0 },
    @{ Ranks = @(4, 8, 16, 32); Seed = 1 },
    @{ Ranks = @(4, 8, 16, 32); Seed = 2 }
)
foreach ($job in $Queue) {
    "[$(Get-Date -Format s)] start ranks=$($job.Ranks -join ',') seed=$($job.Seed)" | Add-Content $Log
    $global:LASTEXITCODE = 0
    & $Runner -Ranks $job.Ranks -Seed $job.Seed
    if ($LASTEXITCODE -ne 0) { "[$(Get-Date -Format s)] FAILED ranks=$($job.Ranks -join ',') seed=$($job.Seed); queue stopped" | Add-Content $Log; exit 1 }
    "[$(Get-Date -Format s)] done ranks=$($job.Ranks -join ',') seed=$($job.Seed)" | Add-Content $Log
}
"[$(Get-Date -Format s)] QUEUE COMPLETE" | Add-Content $Log
