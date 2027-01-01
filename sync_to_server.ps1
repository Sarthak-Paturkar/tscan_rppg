# sync_to_server.ps1 - copy the code (never results) from this laptop folder to the server, in one command.
#
#   powershell -ExecutionPolicy Bypass -File .\sync_to_server.ps1
#   powershell -ExecutionPolicy Bypass -File .\sync_to_server.ps1 -Server user1@<server address>
#
# What it does:
#   1. packs this folder into one compressed stream, leaving out results/, __pycache__ and .git
#   2. sends it over SSH and unpacks it into ~/sakec_tscan_jack/code/rppg_tscan on the server,
#      overwriting the old code files in place (no nesting, no renaming, no drag and drop)
#   3. lists the folder on the server so you can see it arrived
# It asks for the server password once (the same one you type in MobaXterm). Trained models and logs
# live in ~/sakec_tscan_jack/results on the server and are never touched.
# Uses tar and ssh, which are built into Windows 10/11.

param(
    [string]$Server = "user1@node1",
    [string]$RemoteDir = "~/sakec_tscan_jack/code/rppg_tscan"
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

Write-Host "Sending code from $PSScriptRoot to ${Server}:$RemoteDir (results/ is not sent)"
$remote = "mkdir -p $RemoteDir && tar -xzf - -C $RemoteDir && echo 'on the server now:' && ls $RemoteDir"
tar -czf - --exclude=./results --exclude=__pycache__ --exclude=./.git . | ssh $Server $remote
if ($LASTEXITCODE -ne 0) { Write-Host "Sync FAILED (exit code $LASTEXITCODE)"; exit 1 }
Write-Host "Sync done."
