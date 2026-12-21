param(
    [string]$BuildDir = "$PSScriptRoot\..\build",
    [string]$Generator = "Ninja"
)
$ErrorActionPreference = "Stop"
$NativeDir = (Resolve-Path "$PSScriptRoot\..").Path
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
cmake -S $NativeDir -B $BuildDir -G $Generator -DCMAKE_BUILD_TYPE=Release -DANF_STATIC=ON -DANF_BUILD_TESTS=ON
cmake --build $BuildDir --config Release
ctest --test-dir $BuildDir --output-on-failure
