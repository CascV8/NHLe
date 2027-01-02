# Refreshes the prospects' Elite Prospects lines (World Juniors and U18 Worlds included) and pushes them, for Windows
# Task Scheduler on a home PC: Elite Prospects turns GitHub's runners away. Keep a clone just for this, since it's reset
# to the remote on every run:
#     git clone https://github.com/CascV8/NHLe.git $HOME\nhle-refresh
#     powershell -ExecutionPolicy Bypass -File $HOME\nhle-refresh\web\refresh_ep.ps1
$repo = Split-Path $PSScriptRoot
$log = Join-Path $repo "refresh_ep.log"     # the last run's output (not in git)
Set-Location $repo
function Write-Step($text) { "$(Get-Date -Format s) $text" | Out-File $log -Append -Encoding utf8 }
function Stop-Run($text) { Write-Step "FAILED: $text"; exit 1 }
"" | Out-File $log -Encoding utf8

if (-not (Test-Path (Join-Path $repo ".ep-refresh-clone"))) {
    Stop-Run "not a clone made for this job (it gets reset): create an empty .ep-refresh-clone file here if it is"
}
git fetch -q origin nhle-models; if ($LASTEXITCODE) { Stop-Run "git fetch" }
git checkout -q -B nhle-models origin/nhle-models; if ($LASTEXITCODE) { Stop-Run "git checkout" }
git reset -q --hard origin/nhle-models; if ($LASTEXITCODE) { Stop-Run "git reset" }

cmd /c "uv run --no-project --refresh-package puckscrape --with ""puckscrape @ git+https://github.com/CascV8/Puckscrape.git@main"" python web/prospects.py careers >> ""$log"" 2>&1"
if ($LASTEXITCODE) { Stop-Run "web/prospects.py careers" }

git add web/prospects.json web/prospect_ep_careers.json web/prospect_refused_leagues.json
git diff --cached --quiet
if ($LASTEXITCODE -eq 0) { Write-Step "nothing new"; exit 0 }
git commit -q -m "Prospects: Elite Prospects refresh"; if ($LASTEXITCODE) { Stop-Run "git commit" }
git push -q origin nhle-models; if ($LASTEXITCODE) { Stop-Run "git push (the daily job may have pushed meanwhile; the next run starts fresh)" }
Write-Step "pushed"
