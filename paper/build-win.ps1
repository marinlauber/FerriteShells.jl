# Build the JOSS draft PDF locally on Windows.
# Usage: .\build-win.ps1 [-p to drop the draft watermark]
# Output: paper/paper.pdf

$ErrorActionPreference = "Stop"

# Mount the repository root to resolve relative figure paths.
$repoRoot = (Resolve-Path "$PSScriptRoot\..").Path

docker info *> $null
if ($LASTEXITCODE -ne 0) {
    throw "Cannot reach the Docker daemon. Make sure Docker Desktop is running."
}

docker run --rm `
    --volume "${repoRoot}:/data" `
    --env JOURNAL=joss `
    openjournals/inara `
    -o pdf @args paper/paper.md

if ($LASTEXITCODE -ne 0) {
    throw "JOSS PDF compilation failed."
}

Write-Host "Wrote $repoRoot\paper\paper.pdf"