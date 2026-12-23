[CmdletBinding()]
param(
    [string]$Message = 'content: update blog articles'
)

$ErrorActionPreference = 'Continue'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $repo

function Resolve-Tool {
    param([string]$Name, [string]$Fallback)
    $command = Get-Command $Name -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($command) { return $command.Source }
    if (Test-Path -LiteralPath $Fallback) { return $Fallback }
    throw "Required tool not found: $Name"
}

$git = Resolve-Tool 'git.exe' 'C:\Program Files\Git\cmd\git.exe'
$npm = Resolve-Tool 'npm.cmd' 'C:\Program Files\nodejs\npm.cmd'

try {
    $branch = (& $git rev-parse --abbrev-ref HEAD 2>$null).Trim()
    if ($LASTEXITCODE -ne 0 -or $branch -ne 'hexo') {
        throw "Run this script on the 'hexo' branch (current: $branch)."
    }

    $status = @(& $git status --porcelain=v1 --untracked-files=all)
    if ($status.Count -eq 0) {
        Write-Host '[deploy] No uncommitted source changes. Nothing to do.'
        exit 0
    }

    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $cleanLog = Join-Path $env:TEMP "blog-clean-$stamp.log"
    $buildLog = Join-Path $env:TEMP "blog-build-$stamp.log"
    $pushLog = Join-Path $env:TEMP "blog-push-$stamp.log"
    $deployLog = Join-Path $env:TEMP "blog-deploy-$stamp.log"

    Write-Host ('[deploy] Building {0} changed path(s)...' -f $status.Count)
    & $npm run clean *> $cleanLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content -LiteralPath $cleanLog -Tail 30
        throw "hexo clean failed. Log: $cleanLog"
    }
    & $npm run build *> $buildLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content -LiteralPath $buildLog -Tail 40
        throw "hexo build failed. Log: $buildLog"
    }
    if (-not (Test-Path -LiteralPath (Join-Path $repo 'public\index.html'))) {
        throw 'Build finished without public/index.html.'
    }
    $publicCount = @(Get-ChildItem -LiteralPath (Join-Path $repo 'public') -Recurse -File).Count
    Write-Host ('[deploy] Build OK: {0} files' -f $publicCount)

    & $git add -A
    if ($LASTEXITCODE -ne 0) { throw 'git add failed.' }
    & $git diff --cached --quiet
    if ($LASTEXITCODE -eq 0) {
        Write-Host '[deploy] No source changes remain after staging. Nothing to commit.'
        exit 0
    }

    & $git commit -m $Message *> $cleanLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content -LiteralPath $cleanLog -Tail 20
        throw 'git commit failed.'
    }
    $sourceCommit = (& $git rev-parse --short HEAD).Trim()

    & $git push origin hexo *> $pushLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content -LiteralPath $pushLog -Tail 20
        throw "git push origin hexo failed. Log: $pushLog"
    }
    Write-Host ('[deploy] Source pushed: {0} (hexo)' -f $sourceCommit)

    # Before deploying, keep the separate .deploy_git cache in step with main.
    $deployDir = Join-Path $repo '.deploy_git'
    if (-not (Test-Path -LiteralPath (Join-Path $deployDir '.git'))) {
        throw '.deploy_git is missing; see README.md before retrying.'
    }
    & $git -C $deployDir config core.ignorecase false
    $remoteLine = @(& $git ls-remote origin refs/heads/main 2>$null) | Select-Object -First 1
    if ($LASTEXITCODE -ne 0 -or -not $remoteLine) { throw 'Could not read origin/main.' }
    $remoteMain = ($remoteLine -split "`t")[0]
    $cacheHead = (& $git -C $deployDir rev-parse HEAD 2>$null).Trim()
    if ($cacheHead -ne $remoteMain) {
        Write-Host '[deploy] main moved on another computer; refreshing deploy cache...'
        & $git fetch origin main 2>$null
        if ($LASTEXITCODE -ne 0) { throw 'Could not fetch origin/main.' }
        & $git branch -f main origin/main 2>$null
        if ($LASTEXITCODE -ne 0) { throw 'Could not update local main.' }
        & $git -C $deployDir fetch --no-tags $repo '+refs/heads/main:refs/remotes/origin/main' 2>$null
        if ($LASTEXITCODE -ne 0) { throw 'Could not update the deployment cache.' }
        & $git -C $deployDir reset --hard origin/main 2>$null
        if ($LASTEXITCODE -ne 0) { throw 'Could not reset the deployment cache.' }
    }

    & $npm run deploy *> $deployLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content -LiteralPath $deployLog -Tail 30
        throw "hexo deploy failed. Log: $deployLog"
    }

    $siteFull = (& $git -C $deployDir rev-parse HEAD 2>$null).Trim()
    $remoteAfter = @(& $git ls-remote origin refs/heads/main 2>$null) | Select-Object -First 1
    if ($LASTEXITCODE -ne 0 -or -not $remoteAfter) { throw 'Could not verify origin/main after deploy.' }
    $remoteAfterHash = ($remoteAfter -split "`t")[0]
    if ($remoteAfterHash -ne $siteFull) { throw 'Remote main does not match the deployed cache HEAD.' }
    $siteCommit = $siteFull.Substring(0, 8)

    & $git fetch $deployDir 'refs/heads/main:refs/remotes/origin/main' 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) { & $git branch -f main origin/main 2>$null | Out-Null }

    Write-Host ('[deploy] Site deployed: {0} (main)' -f $siteCommit)
    Write-Host '[deploy] GitHub Pages will refresh automatically (usually 30-60 s). No polling needed.'
    Write-Host '[deploy] Only check guide/about pages if counts, categories, routes, or author info changed.'

    foreach ($log in @($cleanLog, $buildLog, $pushLog, $deployLog)) {
        Remove-Item -LiteralPath $log -Force -ErrorAction SilentlyContinue
    }
    exit 0
}
catch {
    Write-Host ('[deploy] ERROR: {0}' -f $_.Exception.Message) -ForegroundColor Red
    exit 1
}
