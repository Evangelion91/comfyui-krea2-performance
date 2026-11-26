[CmdletBinding()]
param(
    [string]$CudaRoot = $env:CUDA_PATH,
    [string]$Python = 'python',
    [string]$CublasLtDll = '',
    [string]$CublasArchive = ''
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$stage = Join-Path $repo 'build'
$destination = Join-Path $repo 'krea2_accel/native'
if (-not $CudaRoot) { throw 'Set CUDA_PATH or specify -CudaRoot (CUDA Toolkit 13.0).' }
$cuda = (Resolve-Path -LiteralPath $CudaRoot).Path
$nvcc = Join-Path $cuda 'bin/nvcc.exe'
$include = Join-Path $cuda 'include'
if (-not (Test-Path -LiteralPath $nvcc -PathType Leaf)) { throw "nvcc.exe missing from $cuda" }

if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue) -or -not $env:INCLUDE -or -not $env:LIB) {
    $programFilesX86 = [Environment]::GetEnvironmentVariable('ProgramFiles(x86)')
    $vswhere = Join-Path $programFilesX86 'Microsoft Visual Studio/Installer/vswhere.exe'
    if (-not (Test-Path -LiteralPath $vswhere -PathType Leaf)) {
        throw 'Install Visual Studio 2022 Build Tools with the x64 C++ workload.'
    }
    $installation = & $vswhere -latest -version '[17.0,18.0)' -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $installation) { throw 'No Visual Studio 2022 C++ x64 build tools were found.' }
    $vcvars = Join-Path $installation 'VC/Auxiliary/Build/vcvars64.bat'
    $buildEnv = & $env:ComSpec /d /c ('call "{0}" >nul && set' -f $vcvars)
    if ($LASTEXITCODE -ne 0) { throw 'Visual Studio environment setup failed.' }
    foreach ($line in $buildEnv) {
        if ($line -match '^(PATH|INCLUDE|LIB|LIBPATH)=(.*)$') {
            [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
        }
    }
}

New-Item -ItemType Directory -Path $stage,$destination -Force | Out-Null
$library = Join-Path $stage 'cublasLt64_13_8.dll'
if ($CublasLtDll) {
    $provided = (Resolve-Path -LiteralPath $CublasLtDll).Path
    $expected = 'CAD63434448E7141629E240EA093AD596A7EF6A0F67B468BA9BC1DF6E1EEEE33'
    if ((Get-FileHash -LiteralPath $provided -Algorithm SHA256).Hash -ne $expected) {
        throw 'The supplied DLL is different from the verified NVIDIA cuBLASLt 13.8.0.4 DLL.'
    }
    if ($provided -ne $library) { Copy-Item -LiteralPath $provided -Destination $library }
} else {
    $fetchArgs = @((Join-Path $PSScriptRoot 'fetch-cublaslt.py'), $library)
    if ($CublasArchive) { $fetchArgs += @('--archive', (Resolve-Path -LiteralPath $CublasArchive).Path) }
    & $Python @fetchArgs
    if ($LASTEXITCODE -ne 0) { throw 'Fetching the pinned cuBLASLt DLL failed.' }
}

$files = @(
    @{Source='rms.cu'; Output='rms.dll'; Flags=@('-arch=sm_120')},
    @{Source='rms-qkv.cu'; Output='rms-qkv.dll'; Flags=@('-arch=sm_120a')},
    @{Source='key_mean.cu'; Output='key-mean.dll'; Flags=@('-arch=sm_120a')},
    @{Source='sage/wrapper.cu'; Output='sage-prefetch.dll'; Flags=@('-arch=sm_120a','--use_fast_math')},
    @{Source='sage-postprocess.cu'; Output='sage-postprocess.dll'; Flags=@('-arch=sm_120a')},
    @{Source='flashinfer/runner.cu'; Output='krea-fc1.dll'; Flags=@('-gencode=arch=compute_120a,code=sm_120a'); Libs=@('cuda.lib')},
    @{Source='flashinfer/qkv.cu'; Output='krea-qkv.dll'; Flags=@('-gencode=arch=compute_120a,code=sm_120a','-DKREA_FC1_DIAGNOSTIC_WAIT'); Libs=@('cuda.lib')}
)
Push-Location -LiteralPath $stage
try {
    foreach ($file in $files) {
        $source = Join-Path (Join-Path $repo 'kernels') $file.Source
        Write-Host "Building $($file.Output)"
        $nvccArgs = @('--shared','-std=c++17','-O3') + $file.Flags + @('-o',$file.Output,$source)
        if ($file.Libs) { $nvccArgs += $file.Libs }
        & $nvcc @nvccArgs
        if ($LASTEXITCODE -ne 0) { throw "nvcc failed for $source" }
    }
    foreach ($name in 'mx','half') {
        $source = Join-Path $repo "kernels/cublaslt/$name.cpp"
        $result = "$name.dll"
        Write-Host "Building $result"
        & cl.exe /nologo /std:c++17 /EHsc /O2 /LD "/I$include" $source /link "/OUT:$result"
        if ($LASTEXITCODE -ne 0) { throw "MSVC failed for $source" }
    }
} finally {
    Pop-Location
}
$built = @($files.Output) + @('mx.dll','half.dll','cublasLt64_13_8.dll')
foreach ($file in $built) {
    Copy-Item -LiteralPath (Join-Path $stage $file) -Destination (Join-Path $destination $file)
}
Write-Host "Built $($built.Count) runtime libraries in $destination"
