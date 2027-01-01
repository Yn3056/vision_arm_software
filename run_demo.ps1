$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
python -m arm_software demo --output outputs/demo
exit $LASTEXITCODE
