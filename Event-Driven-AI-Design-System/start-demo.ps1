<#
.SYNOPSIS
  Sets up the whole Event-Driven AI demo (Projects 1, 2 and 3) in one Windows Terminal window.

.DESCRIPTION
  1. Checks Docker, starts Redis for Projects 2 and 3, and (unless -NoReset) clears old demo data.
  2. Opens one Windows Terminal window with a named tab per process:
       P1-api | P2-api P2-w1 P2-w2 | P3-api P3-extract P3-embed1 P3-index P3-status | P3-embed2 P3-summary
     The last two tabs WAIT for you to press Enter, so you can start them on cue during the demo.
  3. Waits until the three pages answer, then opens them in your browser, plus demo_questions.md.

  Project 3's embed1 starts with EMBED_EXTRA_DELAY_MS=500 so the embedding backlog is easy to see.

.EXAMPLE
  .\start-demo.ps1            # set everything up
  .\start-demo.ps1 -DryRun    # only print what would happen
  .\start-demo.ps1 -NoReset   # keep existing queue/document data
  .\start-demo.ps1 -Stop      # after the demo: stop all demo processes and both Redis containers

.NOTES
  If Windows blocks the script ("running scripts is disabled"), run it like this:
    powershell -ExecutionPolicy Bypass -File .\start-demo.ps1
#>
param(
    [switch]$DryRun,
    [switch]$NoReset,
    [switch]$Stop
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$P1 = Join-Path $Root 'project1-sync-bottleneck'
$P2 = Join-Path $Root 'project2-event-driven'
$P3 = Join-Path $Root 'project3-rag-ingestion'
$Ports = @(8201, 8202, 8203)
$EmbedDelayMs = 500

function Step($text) { Write-Host "==> $text" -ForegroundColor Cyan }
function Warn($text) { Write-Host "    $text" -ForegroundColor Yellow }

function Invoke-InFolder($folder, [scriptblock]$block) {
    # Docker writes normal progress to stderr; in Windows PowerShell 5.1 that would count as an error.
    $ErrorActionPreference = 'Continue'
    Push-Location $folder
    try { & $block } finally { Pop-Location }
}

function Get-DemoProcesses {
    # Only python/uvicorn processes started from this demo folder (never anything else on the machine).
    Get-CimInstance Win32_Process | Where-Object {
        $_.Name -match '^(python|uvicorn)' -and $_.CommandLine -and $_.CommandLine.Contains($Root)
    }
}

# ---------------------------------------------------------------- stop mode
if ($Stop) {
    Step 'Stopping demo processes'
    $procs = @(Get-DemoProcesses)
    foreach ($p in $procs) {
        Write-Host "    stopping $($p.ProcessId): $($p.Name)"
        if (-not $DryRun) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }
    }
    if ($procs.Count -eq 0) { Write-Host '    none running' }
    Step 'Stopping Redis for Projects 2 and 3'
    foreach ($folder in @($P2, $P3)) {
        Write-Host "    docker compose down in $folder"
        if (-not $DryRun) { Invoke-InFolder $folder { docker compose down 2>&1 | Out-Null } }
    }
    Step 'Done. (The Windows Terminal tabs stay open; close the window when you like.)'
    return
}

# ---------------------------------------------------------------- pre-flight checks
Step 'Checking prerequisites'
foreach ($folder in @($P1, $P2, $P3)) {
    $python = Join-Path $folder '.venv\Scripts\python.exe'
    if (-not (Test-Path $python)) { throw "Missing $python - run that project's setup first (see its README)." }
    if (-not (Test-Path (Join-Path $folder '.env'))) { throw "Missing .env in $folder - copy .env.example and fill it in." }
}
if (-not (Get-Command wt.exe -ErrorAction SilentlyContinue)) {
    throw 'Windows Terminal (wt.exe) not found. Install it from the Microsoft Store.'
}

$busy = @(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object { $Ports -contains $_.LocalPort })
if ($busy.Count -gt 0) {
    $list = ($busy | ForEach-Object { $_.LocalPort } | Sort-Object -Unique) -join ', '
    $message = "Port(s) $list already in use - is a demo already running? Run .\start-demo.ps1 -Stop first."
    if ($DryRun) { Warn $message } else { throw $message }
}

if (-not $DryRun) {
    Invoke-InFolder $Root { docker info 2>&1 | Out-Null }
    if ($LASTEXITCODE -ne 0) { throw 'Docker is not running. Start Docker Desktop and try again.' }
}

# ---------------------------------------------------------------- Redis + clean slate
Step 'Starting Redis for Project 2 (port 6380) and Project 3 (port 6382)'
if (-not $DryRun) {
    Invoke-InFolder $P2 { docker compose up -d 2>&1 | Out-Null }
    Invoke-InFolder $P3 { docker compose up -d 2>&1 | Out-Null }
    Start-Sleep -Seconds 2
}

if ($NoReset) {
    Warn 'Skipping reset (-NoReset): old summaries and documents stay.'
} else {
    Step 'Clearing old demo data (Project 2 queue, Project 3 documents)'
    if (-not $DryRun) {
        Invoke-InFolder $P2 { docker compose exec -T redis redis-cli FLUSHDB 2>&1 | Out-Null }
        Invoke-InFolder $P3 { & .\.venv\Scripts\python.exe reset.py }
    }
}

# ---------------------------------------------------------------- terminal tabs
$tabs = @(
    @{ Title = 'P1-api';     Dir = $P1; Cmd = '.\.venv\Scripts\uvicorn app:app --port 8201' },
    @{ Title = 'P2-api';     Dir = $P2; Cmd = '.\.venv\Scripts\uvicorn api:app --port 8202' },
    @{ Title = 'P2-w1';      Dir = $P2; Cmd = '.\.venv\Scripts\python worker.py --name w1' },
    @{ Title = 'P2-w2';      Dir = $P2; Cmd = '.\.venv\Scripts\python worker.py --name w2' },
    @{ Title = 'P3-api';     Dir = $P3; Cmd = '.\.venv\Scripts\uvicorn api:app --port 8203' },
    @{ Title = 'P3-extract'; Dir = $P3; Cmd = '.\.venv\Scripts\python worker.py --stage extract' },
    @{ Title = 'P3-embed1';  Dir = $P3; Cmd = "`$env:EMBED_EXTRA_DELAY_MS='$EmbedDelayMs'; .\.venv\Scripts\python worker.py --stage embed --name embed1" },
    @{ Title = 'P3-index';   Dir = $P3; Cmd = '.\.venv\Scripts\python worker.py --stage index' },
    @{ Title = 'P3-status';  Dir = $P3; Cmd = '.\.venv\Scripts\python queue_status.py --watch' },
    @{ Title = 'P3-embed2';  Dir = $P3; Wait = 'start a 2nd embed worker (scale only the slow stage)';
       Cmd = "`$env:EMBED_EXTRA_DELAY_MS='$EmbedDelayMs'; .\.venv\Scripts\python worker.py --stage embed --name embed2" },
    @{ Title = 'P3-summary'; Dir = $P3; Wait = 'start the summary add-on (fan-out + replay)';
       Cmd = '.\.venv\Scripts\python worker.py --stage summary' }
)

$wtParts = @()
foreach ($tab in $tabs) {
    $cmd = $tab.Cmd
    if ($tab.Wait) {
        $cmd = "Write-Host 'Waiting for your cue: press Enter to $($tab.Wait).' -ForegroundColor Yellow; " +
               "Write-Host '  $($tab.Cmd)' -ForegroundColor DarkGray; [void](Read-Host); $cmd"
    }
    # -EncodedCommand avoids every quoting problem (and Windows Terminal's own ';' separator).
    $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($cmd))
    $wtParts += "new-tab --title `"$($tab.Title)`" --suppressApplicationTitle -d `"$($tab.Dir)`" powershell -NoExit -EncodedCommand $encoded"
}
$wtArgs = '-w event-driven-demo ' + ($wtParts -join ' ; ')

Step "Opening Windows Terminal with $($tabs.Count) tabs"
foreach ($tab in $tabs) {
    $note = ''
    if ($tab.Wait) { $note = '   (waits for Enter)' }
    Write-Host ("    {0,-11} {1}{2}" -f $tab.Title, $tab.Cmd, $note)
}
if ($DryRun) {
    Warn 'Dry run: nothing was started. Run without -DryRun to set everything up.'
    return
}
Start-Process wt.exe -ArgumentList $wtArgs

# ---------------------------------------------------------------- wait for the pages, open the browser
Step 'Waiting for the three pages to answer'
$deadline = (Get-Date).AddSeconds(90)
foreach ($port in $Ports) {
    $up = $false
    while (-not $up -and (Get-Date) -lt $deadline) {
        try {
            Invoke-WebRequest -Uri "http://localhost:$port/" -UseBasicParsing -TimeoutSec 3 | Out-Null
            $up = $true
        } catch { Start-Sleep -Seconds 1 }
    }
    if ($up) { Write-Host "    http://localhost:$port/ is up" }
    else { Warn "http://localhost:$port/ did not answer within 90 s - check its tab in Windows Terminal." }
}

Step 'Opening the pages and the demo questions'
foreach ($port in $Ports) { Start-Process "http://localhost:$port/" }
Start-Process notepad.exe (Join-Path $P3 'demo_questions.md')

Write-Host ''
Write-Host 'Ready. Reminders:' -ForegroundColor Green
Write-Host '  - Zoom the browser to about 125% and copy a paragraph of text for the summarizer pages.'
Write-Host '  - Rate limit: wait at least 1 minute between the Project 1 and Project 2 bursts (100 LLM calls each).'
Write-Host '  - Project 3: press Enter in P3-embed2 to scale, and in P3-summary for the fan-out finale.'
Write-Host '  - Afterwards: .\start-demo.ps1 -Stop'
