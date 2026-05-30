# start_rag_services.ps1
# PowerShell script to start RAG paper management services

Write-Host "════════════════════════════════════════════════════" -ForegroundColor Cyan
Write-Host "Starting RAG Paper Management System" -ForegroundColor Cyan
Write-Host "════════════════════════════════════════════════════" -ForegroundColor Cyan
Write-Host ""

# Activate virtual environment
Write-Host "📦 Activating virtual environment..." -ForegroundColor Yellow
& D:\.venv312\Scripts\Activate.ps1

# Check if venv activated
if ($PROFILE -match "venv312") {
    Write-Host "✅ Virtual environment activated" -ForegroundColor Green
} else {
    Write-Host "⚠️  Virtual environment activation may have failed" -ForegroundColor Yellow
}

# Change to MCP directory
Set-Location D:\mcp

Write-Host ""
Write-Host "🔍 Starting Paper Watcher..." -ForegroundColor Yellow
Write-Host "   (Monitoring D:\papers for new PDFs)" -ForegroundColor Gray

# Start paper watcher in a new PowerShell window
Start-Process powershell -ArgumentList "-NoExit", "-Command", "python paper_watcher.py watch" -WindowStyle Normal

Start-Sleep -Seconds 2

Write-Host ""
Write-Host "🚀 Starting Upload API..." -ForegroundColor Yellow
Write-Host "   (Open http://localhost:8000 in your browser)" -ForegroundColor Gray

# Start upload API in a new PowerShell window
Start-Process powershell -ArgumentList "-NoExit", "-Command", "python upload_api.py" -WindowStyle Normal

Write-Host ""
Write-Host "════════════════════════════════════════════════════" -ForegroundColor Green
Write-Host "✅ Services started!" -ForegroundColor Green
Write-Host "════════════════════════════════════════════════════" -ForegroundColor Green
Write-Host ""
Write-Host "📍 Paper Watcher: Monitoring D:\papers" -ForegroundColor Cyan
Write-Host "🌐 Web UI: http://localhost:8000" -ForegroundColor Cyan
Write-Host "📋 Logs: D:\mcp\logs\" -ForegroundColor Cyan
Write-Host ""
Write-Host "Press Ctrl+C to stop or close the service windows." -ForegroundColor Gray
