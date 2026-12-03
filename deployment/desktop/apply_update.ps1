[CmdletBinding()]
param([string]$InstallPath, [switch]$NoLaunch)

$ErrorActionPreference = 'Stop'
if (-not $InstallPath) {
    Add-Type -AssemblyName System.Windows.Forms
    $picker = [Windows.Forms.FolderBrowserDialog]::new()
    try {
        $picker.Description = '选择原 ResearchPulse 的解压目录（包含 app、runtime 和启动程序）'
        if ($picker.ShowDialog() -ne 'OK') { return }
        $InstallPath = $picker.SelectedPath
    } finally { $picker.Dispose() }
}
$python = Join-Path $InstallPath 'runtime/python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    throw '请选择原 ResearchPulse 的完整解压目录。'
}
$options = @()
if ($NoLaunch) { $options += '--no-launch' }
& $python -IB -X utf8 (Join-Path $PSScriptRoot 'apply_update.py') $InstallPath @options
exit $LASTEXITCODE
