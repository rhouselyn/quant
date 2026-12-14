param([switch]$Apply)
$ErrorActionPreference = 'Stop'
$project = 'C:\Users\14815\Projects\quant'
$central = Join-Path $project 'outputs\research_worker_v1'
$target = Join-Path $central 'host_a003'
$out = Join-Path $central 'atomic_upgrade_a004'
function Read-SharedJson([string]$path) {
    $stream = [IO.File]::Open($path, [IO.FileMode]::Open, [IO.FileAccess]::Read,
        [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete)
    $reader = [IO.StreamReader]::new($stream)
    try { return ($reader.ReadToEnd() | ConvertFrom-Json) } finally { $reader.Dispose() }
}
$state = Read-SharedJson (Join-Path $central 'queue\state\worker_atomic_upgrade_a004_boundary.json')
$heartbeat = Read-SharedJson (Join-Path $central 'queue\state\heartbeat.json')
$owner = Read-SharedJson (Join-Path $central 'queue\worker.lock')
if ($state.state -ne 'running' -or $heartbeat.attempt -ne 'worker-atomic-upgrade-a004' -or
    $state.worker.pid -ne $owner.pid -or $heartbeat.pid -ne $owner.pid) { throw 'maintenance does not own worker' }
if (Test-Path -LiteralPath (Join-Path $project 'outputs\dataset_v2\gpu.lock')) { throw 'GPU lease still present' }
$all = @(Get-CimInstance Win32_Process)
$oldWorker = $all | Where-Object ProcessId -eq $owner.pid
if (-not $oldWorker -or $oldWorker.CommandLine -notlike '*host_a002\durable_research_worker.py*') { throw 'old worker identity differs' }
$unix = ([DateTimeOffset]$oldWorker.CreationDate).ToUnixTimeMilliseconds() / 1000
if ([Math]::Abs($unix - $owner.create_time) -gt .002) { throw 'worker PID reused' }
$treeIds = [Collections.Generic.HashSet[int]]::new()
$null = $treeIds.Add([int]$owner.pid)
do {
    $added = $false
    foreach ($process in $all) {
        if ($treeIds.Contains([int]$process.ParentProcessId) -and $treeIds.Add([int]$process.ProcessId)) { $added = $true }
    }
} while ($added)
$tree = @($all | Where-Object { $treeIds.Contains([int]$_.ProcessId) })
foreach ($process in $tree) {
    if ($process.ProcessId -eq $owner.pid) { continue }
    if ($process.Name -eq 'conhost.exe') { continue }
    if ($process.CommandLine -notlike '*worker_boundary_maintenance.py*' -and
        $process.CommandLine -notlike '*worker_atomic_upgrade_a00*_boundary.0.payload.json*') {
        throw "non-maintenance child $($process.ProcessId): $($process.CommandLine)"
    }
}
$manifest = Read-SharedJson (Join-Path $target 'manifest.json')
foreach ($entry in $manifest.files.PSObject.Properties) {
    if ((Get-FileHash -LiteralPath $entry.Name -Algorithm SHA256).Hash.ToLower() -ne $entry.Value) { throw 'target host hash mismatch' }
}
$task = Get-ScheduledTask -TaskName QuantResearchWorker
if ($task.State -ne 'Running' -or $task.Actions.Count -ne 1 -or $task.Actions[0].Arguments -notlike '*host_a002\durable_research_worker.py*') { throw 'Task action changed' }
Write-Output "Verified maintenance-only tree: $($tree.ProcessId -join ',')"
if (-not $Apply) { return }
New-Item -ItemType Directory -Path $out -Force | Out-Null
Export-ScheduledTask -TaskName QuantResearchWorker | Set-Content -LiteralPath (Join-Path $out 'scheduled_task_before.xml') -Encoding utf8
$tree | Select-Object ProcessId,ParentProcessId,CreationDate,CommandLine | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $out 'maintenance_tree_before.json') -Encoding utf8
$action = New-ScheduledTaskAction -Execute $task.Actions[0].Execute -Argument ($task.Actions[0].Arguments.Replace('host_a002','host_a003')) -WorkingDirectory $target
Set-ScheduledTask -TaskName QuantResearchWorker -Action $action | Out-Null
$again = Read-SharedJson (Join-Path $central 'queue\state\heartbeat.json')
if ($again.attempt -ne 'worker-atomic-upgrade-a004' -or $again.pid -ne $owner.pid) { throw 'boundary lost before stop' }
Stop-ScheduledTask -TaskName QuantResearchWorker
Start-Sleep -Milliseconds 750
# Kill only surviving identities from the already-verified harmless tree.
foreach ($process in $tree) {
    $live = Get-CimInstance Win32_Process -Filter "ProcessId=$($process.ProcessId)"
    if ($live -and $live.CreationDate -eq $process.CreationDate) { Stop-Process -Id $live.ProcessId -Force -ErrorAction SilentlyContinue }
}
Start-Sleep -Milliseconds 500
foreach ($process in $tree) {
    $live = Get-CimInstance Win32_Process -Filter "ProcessId=$($process.ProcessId)"
    if ($live -and $live.CreationDate -eq $process.CreationDate) { throw 'old maintenance identity survived stop' }
}
@{ committed = $true; old_worker_pid = $owner.pid; research_interrupted = $false; target_host = $target } |
    ConvertTo-Json | Set-Content -LiteralPath (Join-Path $out 'host_switch_committed.json') -Encoding utf8
Start-ScheduledTask -TaskName QuantResearchWorker
Get-ScheduledTask -TaskName QuantResearchWorker | Select-Object TaskName,State,Actions
