#!/usr/bin/env python3
"""
Test connection to W4A server from different IP addresses
"""

import requests
import sys
from typing import List

def test_connection(url: str, timeout: int = 5) -> bool:
    """Test connection to a URL."""
    try:
        print(f"Testing {url}...", end=" ")
        response = requests.get(url, timeout=timeout)
        print(f"✓ SUCCESS (Status: {response.status_code})")
        return True
    except requests.exceptions.ConnectTimeout:
        print("✗ TIMEOUT")
        return False
    except requests.exceptions.ConnectionError as e:
        print(f"✗ CONNECTION ERROR: {e}")
        return False
    except Exception as e:
        print(f"✗ ERROR: {e}")
        return False

def main():
    """Test various IP addresses and ports."""
    print("W4A Server Connection Test")
    print("=" * 40)
    
    # Common IP addresses to test
    test_urls = [
        "http://172.30.231.157:8000",  # Original WSL IP
        "http://172.30.231.1:8000",    # WSL2 host IP
        "http://192.168.1.100:8000",   # Common home network IP
        "http://192.168.0.100:8000",   # Another common home network IP
        "http://10.0.0.100:8000",      # Another common network IP
    ]
    
    print("Testing common IP addresses...")
    print("(Replace with your actual Windows IP address)")
    print()
    
    successful_connections = []
    
    for url in test_urls:
        if test_connection(url):
            successful_connections.append(url)
        print()
    
    if successful_connections:
        print("✅ Successful connections found:")
        for url in successful_connections:
            print(f"  - {url}")
        print()
        print("Update your config with one of these URLs:")
        print("python train_remote_w4a.py --server-url <SUCCESSFUL_URL>")
    else:
        print("❌ No successful connections found.")
        print()
        print("Troubleshooting steps:")
        print("1. Make sure your W4A server is running on Windows")
        print("2. Find your Windows IP address with: ipconfig")
        print("3. Update the server_url in configs/remote_w4a_config.yaml")
        print("4. Or use: python train_remote_w4a.py --server-url http://YOUR_WINDOWS_IP:8000")
        print()
        print("Common Windows IP addresses to try:")
        print("- 192.168.1.x (most home networks)")
        print("- 192.168.0.x (some home networks)")
        print("- 10.0.0.x (some corporate networks)")

if __name__ == "__main__":
    main()


