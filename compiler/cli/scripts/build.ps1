param(
    [string]$OutDir = "$PSScriptRoot\..\dist"
)
$ErrorActionPreference = "Stop"
$FrontendDir = (Resolve-Path "$PSScriptRoot\..").Path
$RepoRoot = (Resolve-Path "$PSScriptRoot\..\..\..").Path

$Version = "1.1.0"
$CompatPath = Join-Path $RepoRoot "compat.json"
if (Test-Path $CompatPath) {
    $Compat = Get-Content -Raw $CompatPath | ConvertFrom-Json
    if ($Compat.release_version) { $Version = [string]$Compat.release_version }
}
$GitCommit = "dev"
try {
    $sha = (& git -C $RepoRoot rev-parse --short=8 HEAD 2>$null)
    if ($LASTEXITCODE -eq 0 -and $sha) { $GitCommit = $sha.Trim() }
} catch {}
$BuildDate = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
$CompatPkg = "github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/compat"
$LdFlags = "-s -w -X $CompatPkg.FrontendVersion=$Version -X $CompatPkg.GitCommit=$GitCommit -X $CompatPkg.BuildDate=$BuildDate"

Push-Location $FrontendDir
try {
    $env:CGO_ENABLED = "0"
    $Targets = @(
        @{ OS = "windows"; Arch = "amd64"; Dir = "windows-amd64"; Out = "anf.exe" },
        @{ OS = "linux";   Arch = "amd64"; Dir = "linux-amd64";   Out = "anf" },
        @{ OS = "linux";   Arch = "arm64"; Dir = "linux-arm64";   Out = "anf" }
    )
    foreach ($t in $Targets) {
        $dest = Join-Path $OutDir $t.Dir
        New-Item -ItemType Directory -Force -Path $dest | Out-Null
        $env:GOOS = $t.OS; $env:GOARCH = $t.Arch
        go build -trimpath -ldflags="$LdFlags" -o (Join-Path $dest $t.Out) ./cmd/anf
        if ($LASTEXITCODE -ne 0) { throw "go build failed for $($t.Dir)" }
        Copy-Item -Force "locales\*.json" "$dest\"
        foreach ($doc in @("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES")) {
            $src = Join-Path $RepoRoot $doc
            if (Test-Path $src) { Copy-Item -Force $src "$dest\" }
        }
    }
    Write-Host "Built anf v$Version (git=$GitCommit, built=$BuildDate) for 3 platforms into $OutDir"
} finally {
    Pop-Location
}
