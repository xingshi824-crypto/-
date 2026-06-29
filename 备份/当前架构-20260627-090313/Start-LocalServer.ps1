param(
    [switch]$NoBrowser
)

[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$ErrorActionPreference = "Stop"

$Root = [System.IO.Path]::GetFullPath($PSScriptRoot)
$Listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
$Listener.Start()
$Port = ([System.Net.IPEndPoint]$Listener.LocalEndpoint).Port
$Url = "http://127.0.0.1:$Port/"

$MimeTypes = @{
    ".html" = "text/html; charset=utf-8"
    ".css"  = "text/css; charset=utf-8"
    ".js"   = "application/javascript; charset=utf-8"
    ".json" = "application/json; charset=utf-8"
    ".txt"  = "text/plain; charset=utf-8"
    ".png"  = "image/png"
    ".jpg"  = "image/jpeg"
    ".jpeg" = "image/jpeg"
    ".svg"  = "image/svg+xml"
    ".ico"  = "image/x-icon"
}

function Send-Response {
    param(
        [System.Net.Sockets.NetworkStream]$Stream,
        [int]$StatusCode,
        [string]$StatusText,
        [byte[]]$Body,
        [string]$ContentType = "text/plain; charset=utf-8"
    )

    $HeaderText = "HTTP/1.1 $StatusCode $StatusText`r`n" +
        "Content-Type: $ContentType`r`n" +
        "Content-Length: $($Body.Length)`r`n" +
        "Cache-Control: no-cache`r`n" +
        "X-Content-Type-Options: nosniff`r`n" +
        "Connection: close`r`n`r`n"
    $HeaderBytes = [System.Text.Encoding]::ASCII.GetBytes($HeaderText)
    $Stream.Write($HeaderBytes, 0, $HeaderBytes.Length)
    if ($Body.Length -gt 0) {
        $Stream.Write($Body, 0, $Body.Length)
    }
    $Stream.Flush()
}

function Open-Browser {
    param([string]$TargetUrl)

    $ChromeCandidates = @(
        (Join-Path ${env:ProgramFiles} "Google\Chrome\Application\chrome.exe"),
        (Join-Path ${env:ProgramFiles(x86)} "Google\Chrome\Application\chrome.exe"),
        (Join-Path $env:LOCALAPPDATA "Google\Chrome\Application\chrome.exe")
    )

    foreach ($Chrome in $ChromeCandidates) {
        if ($Chrome -and (Test-Path -LiteralPath $Chrome)) {
            Start-Process -FilePath $Chrome -ArgumentList $TargetUrl
            return
        }
    }
    Start-Process $TargetUrl
}

Write-Host ""
Write-Host "Hand AR filter server started." -ForegroundColor Green
Write-Host "URL: $Url"
Write-Host "Close this window to stop the server."
Write-Host ""

if (-not $NoBrowser) {
    Open-Browser -TargetUrl $Url
}

try {
    while ($true) {
        $Client = $Listener.AcceptTcpClient()
        try {
            $Client.ReceiveTimeout = 5000
            $Client.SendTimeout = 5000
            $Stream = $Client.GetStream()
            $Stream.ReadTimeout = 5000
            $Stream.WriteTimeout = 5000
            $Reader = [System.IO.StreamReader]::new(
                $Stream,
                [System.Text.Encoding]::ASCII,
                $false,
                4096,
                $true
            )
            $RequestLine = $Reader.ReadLine()
            if ([string]::IsNullOrWhiteSpace($RequestLine)) {
                continue
            }

            while ($true) {
                $HeaderLine = $Reader.ReadLine()
                if ([string]::IsNullOrEmpty($HeaderLine)) {
                    break
                }
            }

            $Parts = $RequestLine.Split(" ")
            if ($Parts.Length -lt 2 -or $Parts[0] -ne "GET") {
                $Body = [System.Text.Encoding]::UTF8.GetBytes("Only GET requests are supported.")
                Send-Response -Stream $Stream -StatusCode 405 -StatusText "Method Not Allowed" -Body $Body
                continue
            }

            $RequestPath = [System.Uri]::UnescapeDataString(($Parts[1] -split "\?")[0])
            if ($RequestPath -eq "/") {
                $RequestPath = "/index.html"
            }

            $RelativePath = $RequestPath.TrimStart("/").Replace("/", [System.IO.Path]::DirectorySeparatorChar)
            $FilePath = [System.IO.Path]::GetFullPath((Join-Path $Root $RelativePath))
            $RootPrefix = $Root.TrimEnd([System.IO.Path]::DirectorySeparatorChar) +
                [System.IO.Path]::DirectorySeparatorChar

            if (-not $FilePath.StartsWith($RootPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
                $Body = [System.Text.Encoding]::UTF8.GetBytes("Forbidden path.")
                Send-Response -Stream $Stream -StatusCode 403 -StatusText "Forbidden" -Body $Body
                continue
            }

            if (-not (Test-Path -LiteralPath $FilePath -PathType Leaf)) {
                $Body = [System.Text.Encoding]::UTF8.GetBytes("File not found.")
                Send-Response -Stream $Stream -StatusCode 404 -StatusText "Not Found" -Body $Body
                continue
            }

            $Extension = [System.IO.Path]::GetExtension($FilePath).ToLowerInvariant()
            $ContentType = if ($MimeTypes.ContainsKey($Extension)) {
                $MimeTypes[$Extension]
            } else {
                "application/octet-stream"
            }
            $Body = [System.IO.File]::ReadAllBytes($FilePath)
            Send-Response -Stream $Stream -StatusCode 200 -StatusText "OK" -Body $Body -ContentType $ContentType
        } catch {
            Write-Warning "Request failed: $($_.Exception.Message)"
        } finally {
            if ($Reader) {
                $Reader.Dispose()
            }
            if ($Stream) {
                $Stream.Dispose()
            }
            $Client.Dispose()
        }
    }
} finally {
    $Listener.Stop()
}
