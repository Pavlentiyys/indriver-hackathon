#!/usr/bin/env python3
"""
Quick start script for inDrive Car Condition Assessment API
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path


def check_uv_installed():
    """Check if uv is installed"""
    try:
        result = subprocess.run(['uv', '--version'], capture_output=True, text=True)
        return result.returncode == 0
    except FileNotFoundError:
        return False


def install_uv():
    """Install uv package manager"""
    print("Installing uv...")
    if os.name == 'nt':  # Windows
        cmd = 'powershell -c "irm https://astral.sh/uv/install.ps1 | iex"'
    else:  # Unix-like
        cmd = 'curl -LsSf https://astral.sh/uv/install.sh | sh'
    
    os.system(cmd)


def setup_environment():
    """Setup virtual environment and install dependencies"""
    print("Setting up virtual environment...")
    subprocess.run(['uv', 'venv'], check=True)
    
    print("Installing dependencies...")
    subprocess.run(['uv', 'pip', 'install', '-e', '.'], check=True)


def start_server(host='0.0.0.0', port=8000, reload=False):
    """Start the FastAPI server"""
    print(f"Starting server on {host}:{port}")
    cmd = ['uv', 'run', 'uvicorn', 'main:app', 
           '--host', host, '--port', str(port)]
    
    if reload:
        cmd.append('--reload')
    
    subprocess.run(cmd)


def main():
    parser = argparse.ArgumentParser(description='inDrive Car Condition Assessment API')
    parser.add_argument('--host', default='0.0.0.0', help='Host to bind to')
    parser.add_argument('--port', type=int, default=8000, help='Port to bind to')
    parser.add_argument('--reload', action='store_true', help='Enable auto-reload')
    parser.add_argument('--setup-only', action='store_true', help='Only setup environment')
    
    args = parser.parse_args()
    
    # Check if we're in the right directory
    if not Path('main.py').exists():
        print("Error: main.py not found. Please run this script from the project root.")
        sys.exit(1)
    
    # Check if uv is installed
    if not check_uv_installed():
        print("uv not found. Installing...")
        install_uv()
        if not check_uv_installed():
            print("Failed to install uv. Please install manually:")
            print("Windows: powershell -c \"irm https://astral.sh/uv/install.ps1 | iex\"")
            print("Unix: curl -LsSf https://astral.sh/uv/install.sh | sh")
            sys.exit(1)
    
    # Setup environment if .venv doesn't exist
    if not Path('.venv').exists():
        setup_environment()
    
    if args.setup_only:
        print("Environment setup complete!")
        return
    
    # Start the server
    try:
        start_server(args.host, args.port, args.reload)
    except KeyboardInterrupt:
        print("\nShutting down server...")
    except Exception as e:
        print(f"Error starting server: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
