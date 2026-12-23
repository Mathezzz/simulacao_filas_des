param(
    [string]$ServiceName = "simulacao-filas-des",
    [string]$Region = "us-central1",
    [string]$ProjectId = ""
)

$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
$EnvFile = Join-Path $RootDir ".env"
$TmpYaml = Join-Path $env:TEMP "cloudrun_env_$(Get-Random).yaml"

if (-not (Test-Path $EnvFile)) {
    throw "Arquivo .env nao encontrado em $EnvFile"
}

try {
    $yamlLines = @()
    foreach ($line in Get-Content $EnvFile) {
        $trimmed = $line.Trim()
        if (-not $trimmed -or $trimmed.StartsWith("#")) { continue }
        $idx = $trimmed.IndexOf("=")
        if ($idx -lt 1) { continue }
        $key = $trimmed.Substring(0, $idx).Trim()
        $val = $trimmed.Substring($idx + 1).Trim().Trim('"').Trim("'")
        $escaped = $val.Replace('"', '\"')
        $yamlLines += "${key}: `"${escaped}`""
    }
    $yamlLines | Set-Content -Path $TmpYaml -Encoding UTF8

    $args = @(
        "run", "deploy", $ServiceName,
        "--source", $RootDir,
        "--region", $Region,
        "--platform", "managed",
        "--allow-unauthenticated",
        "--max-instances", "1",
        "--session-affinity",
        "--timeout", "300",
        "--env-vars-file", $TmpYaml
    )
    if ($ProjectId) {
        $args += @("--project", $ProjectId)
    }

    Write-Host "Iniciando deploy de '$ServiceName' na regiao '$Region'..."
    & gcloud @args
}
finally {
    if (Test-Path $TmpYaml) {
        Remove-Item $TmpYaml -Force
    }
}
