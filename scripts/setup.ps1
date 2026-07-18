$ErrorActionPreference = "Stop"
$environmentName = "patchcore"

if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    throw "Conda was not found. Run this script from Anaconda Prompt."
}

$environmentExists = conda env list --json |
    ConvertFrom-Json |
    Select-Object -ExpandProperty envs |
    Where-Object { (Split-Path $_ -Leaf) -eq $environmentName }

if (-not $environmentExists) {
    Write-Host "Creating Conda environment: $environmentName"
    conda create -n $environmentName python=3.10 pip -y
}

conda run -n $environmentName python -m pip install --upgrade pip

conda run -n $environmentName python -c "import torch, torchvision" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing CUDA-enabled PyTorch"
    conda run -n $environmentName python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
}

conda run -n $environmentName python -m pip install -r (Join-Path $PSScriptRoot "..\requirements.txt")
conda run -n $environmentName python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

Write-Host "Setup complete. Activate the environment with: conda activate $environmentName"
