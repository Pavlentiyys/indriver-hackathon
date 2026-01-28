# PowerShell script for quick start of inDrive Car Condition Assessment API

param(
    [string]$ServerHost = "0.0.0.0",
    [int]$Port = 8000,
    [switch]$Reload,
    [switch]$SetupOnly,
    [switch]$Help
)

if ($Help) {
    Write-Host "inDrive Car Condition Assessment API - Quick Start Script"
    Write-Host ""
    Write-Host "Usage:"
    Write-Host "  .\start.ps1 [options]"
    Write-Host ""
    Write-Host "Options:"
    Write-Host "  -Host <host>     Host to bind to (default: 0.0.0.0)"
    Write-Host "  -Port <port>     Port to bind to (default: 8000)"
    Write-Host "  -Reload          Enable auto-reload for development"
    Write-Host "  -SetupOnly       Only setup environment, don't start server"
    Write-Host "  -Help            Show this help message"
    Write-Host ""
    Write-Host "Examples:"
    Write-Host "  .\start.ps1                    # Start with defaults"
    Write-Host "  .\start.ps1 -Port 3000 -Reload # Start on port 3000 with reload"
    Write-Host "  .\start.ps1 -SetupOnly         # Only setup environment"
    exit 0
}

# Check if we're in the right directory
if (-not (Test-Path "main.py")) {
    Write-Error "main.py not found. Please run this script from the project root."
    exit 1
}

# Function to check if uv is installed
function Test-UvInstalled {
    try {
        uv --version 2>$null | Out-Null
        return $?
    }
    catch {
        return $false
    }
}

# Function to install uv
function Install-Uv {
    Write-Host "Installing uv package manager..." -ForegroundColor Yellow
    try {
        powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
        Write-Host "uv installed successfully!" -ForegroundColor Green
    }
    catch {
        Write-Error "Failed to install uv. Please install manually:"
        Write-Host "powershell -c `"irm https://astral.sh/uv/install.ps1 | iex`""
        exit 1
    }
}

# Function to setup environment
function Initialize-Environment {
    Write-Host "Setting up virtual environment..." -ForegroundColor Yellow
    uv venv
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed to create virtual environment"
        exit 1
    }
    
    Write-Host "Installing dependencies..." -ForegroundColor Yellow
    uv pip install -e .
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed to install dependencies"
        exit 1
    }
    
    Write-Host "Environment setup complete!" -ForegroundColor Green
}

# Function to start server
function Start-Server {
    Write-Host "Starting inDrive Car Condition Assessment API..." -ForegroundColor Green
    Write-Host "Server will be available at:" -ForegroundColor Cyan
    Write-Host "  Demo Interface: http://$ServerHost`:$Port" -ForegroundColor Cyan
    Write-Host "  API Docs: http://$ServerHost`:$Port/docs" -ForegroundColor Cyan
    Write-Host "  ReDoc: http://$ServerHost`:$Port/redoc" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Press Ctrl+C to stop the server" -ForegroundColor Yellow
    Write-Host ""
    
    $uvicornArgs = @("run", "uvicorn", "main:app", "--host", $ServerHost, "--port", $Port.ToString())
    if ($Reload) {
        $uvicornArgs += "--reload"
    }
    
    try {
        & uv @uvicornArgs
    }
    catch {
        Write-Error "Failed to start server: $_"
        exit 1
    }
}

# Main execution
Write-Host "🚗 inDrive Car Condition Assessment API" -ForegroundColor Magenta
Write-Host "========================================" -ForegroundColor Magenta
Write-Host ""

# Check if uv is installed
if (-not (Test-UvInstalled)) {
    Write-Host "uv package manager not found." -ForegroundColor Red
    Install-Uv
    
    # Refresh PATH and check again
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
    if (-not (Test-UvInstalled)) {
        Write-Error "uv installation failed. Please restart PowerShell and try again."
        exit 1
    }
}

# Setup environment if needed
if (-not (Test-Path ".venv")) {
    Initialize-Environment
}
else {
    Write-Host "Virtual environment already exists." -ForegroundColor Green
}

if ($SetupOnly) {
    Write-Host "Setup complete! You can now run the server with:" -ForegroundColor Green
    Write-Host "  .\start.ps1" -ForegroundColor Cyan
    exit 0
}

# Start the server
Start-Server
