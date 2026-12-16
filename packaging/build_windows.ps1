# Copyright (C) 2026 RWTH Aachen University, Werkzeugmaschinenlabor WZL
# SPDX-License-Identifier: GPL-3.0-only

param(
    [switch]$Core,
    [switch]$WithML,
    [string]$PythonExe = "python",
    [string]$AppName = "LabelingTool",
    [string]$BundleId = "org.labelingtool.app",
    [string]$IconPath = ""
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$SpecPath = Join-Path $ScriptDir "labeling_tool.spec"
$DistDir = Join-Path $ScriptDir "dist/windows"
$WorkDir = Join-Path $ScriptDir "build/windows"
$PackageInit = Join-Path (Split-Path -Parent $ScriptDir) "src/labeling_tool/__init__.py"
$VersionText = Get-Content -Raw -Path $PackageInit
if ($VersionText -notmatch '__version__\s*=\s*"(?<version>\d{4}\.\d{2}\.\d{2}\.\d{2})"') {
    throw "No valid YYYY.MM.DD.NN version was found in $PackageInit."
}
$Version = $Matches.version
$VersionParts = $Version.Split('.')
$ArtifactVersion = "{0}-{1}-{2}.{3}" -f $VersionParts[0], $VersionParts[1], $VersionParts[2], $VersionParts[3]
$ArchLabel = switch ($env:PROCESSOR_ARCHITECTURE) {
    "AMD64" { "x86_64" }
    "ARM64" { "arm64" }
    default { $env:PROCESSOR_ARCHITECTURE.ToLowerInvariant() }
}
$ZipPath = Join-Path $DistDir "${AppName}_${ArtifactVersion}_windows-${ArchLabel}.zip"

$IncludeML = "1"
if ($Core.IsPresent) {
    $IncludeML = "0"
}
if ($WithML.IsPresent) {
    $IncludeML = "1"
}

$env:LABEL_TOOL_APP_NAME = $AppName
$env:LABEL_TOOL_BUNDLE_ID = $BundleId
$env:LABEL_TOOL_BUILD_INCLUDE_ML = $IncludeML
$env:LABEL_TOOL_BUILD_ICON = $IconPath

New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null

& $PythonExe -m PyInstaller `
    --noconfirm `
    --clean `
    --distpath $DistDir `
    --workpath $WorkDir `
    $SpecPath

Write-Host "PyInstaller build complete: $(Join-Path $DistDir $AppName)"
$AppPath = Join-Path $DistDir $AppName
if (Test-Path $ZipPath) {
    Remove-Item -Force $ZipPath
}
Compress-Archive -Path $AppPath -DestinationPath $ZipPath -CompressionLevel Optimal
Write-Host "ZIP archive created: $ZipPath"
Write-Host "An installer can be created from dist/windows with a tool such as Inno Setup."
