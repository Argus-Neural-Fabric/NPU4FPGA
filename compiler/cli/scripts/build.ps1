param(
    [string]$OutDir = "$PSScriptRoot\..\dist"
)
$ErrorActionPreference = "Stop"
$FrontendDir = (Resolve-Path "$PSScriptRoot\..").Path
Push-Location $FrontendDir
try {
    $env:CGO_ENABLED = "0"
    New-Item -ItemType Directory -Force -Path "$OutDir\windows-amd64", "$OutDir\linux-amd64", "$OutDir\linux-arm64" | Out-Null
    $env:GOOS = "windows"; $env:GOARCH = "amd64"
    go build -trimpath -ldflags="-s -w" -o "$OutDir\windows-amd64\anf.exe" ./cmd/anf
    $env:GOOS = "linux"; $env:GOARCH = "amd64"
    go build -trimpath -ldflags="-s -w" -o "$OutDir\linux-amd64\anf" ./cmd/anf
    $env:GOOS = "linux"; $env:GOARCH = "arm64"
    go build -trimpath -ldflags="-s -w" -o "$OutDir\linux-arm64\anf" ./cmd/anf
    Copy-Item -Force "locales\*.json" "$OutDir\windows-amd64\"
    Copy-Item -Force "locales\*.json" "$OutDir\linux-amd64\"
    Copy-Item -Force "locales\*.json" "$OutDir\linux-arm64\"
} finally {
    Pop-Location
}
