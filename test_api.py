"""
Test script for car condition assessment API.
"""

import asyncio
import aiohttp
import json
from pathlib import Path

API_BASE_URL = "http://localhost:8000"


async def test_health_endpoint():
    """Test health check endpoint."""
    async with aiohttp.ClientSession() as session:
        async with session.get(f"{API_BASE_URL}/health") as response:
            assert response.status == 200
            data = await response.json()
            print("Health check:", data)
            return data


async def test_analyze_endpoint(image_path: str):
    """Test car condition analysis endpoint."""
    if not Path(image_path).exists():
        print(f"Image file not found: {image_path}")
        return None
    
    async with aiohttp.ClientSession() as session:
        with open(image_path, 'rb') as f:
            data = aiohttp.FormData()
            data.add_field('file', f, filename='test_car.jpg', content_type='image/jpeg')
            
            async with session.post(f"{API_BASE_URL}/analyze", data=data) as response:
                if response.status == 200:
                    result = await response.json()
                    print("Analysis result:")
                    print(json.dumps(result, indent=2))
                    return result
                else:
                    error = await response.text()
                    print(f"Error {response.status}: {error}")
                    return None


async def main():
    """Run all tests."""
    print("Testing inDrive Car Condition Assessment API")
    print("=" * 50)
    
    # Test health endpoint
    print("\n1. Testing health endpoint...")
    try:
        await test_health_endpoint()
        print("✅ Health check passed")
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return
    
    # Test analysis endpoint
    print("\n2. Testing analysis endpoint...")
    
    # You can add a test image here
    test_image_path = "test_car.jpg"  # Replace with actual image path
    
    try:
        result = await test_analyze_endpoint(test_image_path)
        if result:
            print("✅ Analysis test passed")
            
            # Validate response structure
            required_fields = ['cleanliness', 'damage', 'overall_confidence', 'processing_time_ms']
            for field in required_fields:
                assert field in result, f"Missing field: {field}"
            
            print("✅ Response structure validation passed")
        else:
            print("❌ Analysis test failed")
    except FileNotFoundError:
        print("⚠️  No test image found. Skipping analysis test.")
        print("   To test analysis, place a car image at 'test_car.jpg'")
    except Exception as e:
        print(f"❌ Analysis test failed: {e}")


if __name__ == "__main__":
    asyncio.run(main())
