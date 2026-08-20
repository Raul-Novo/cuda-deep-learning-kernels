$ErrorActionPreference = "Stop"

if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) {
    Write-Host "nvcc was not found in PATH."
    Write-Host "Install the CUDA Toolkit and open a new terminal."
    exit 1
}

nvcc -O2 -std=c++17 main.cu -o cuda_kernels.exe

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "Built cuda_kernels.exe"
Write-Host "Run it with:"
Write-Host ".\cuda_kernels.exe"
