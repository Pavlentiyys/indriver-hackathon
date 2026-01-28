# Car Condition Assessment - Usage Examples

This document provides practical examples of how to use the inDrive Car Condition Assessment API.

## 🌐 Web Interface

The simplest way to test the API is through the built-in web interface:

1. Start the server: `python main.py`
2. Open browser: http://localhost:8000
3. Upload a car image and get instant results

## 📡 API Integration Examples

### Python Client

```python
import requests
from pathlib import Path

def analyze_car_photo(image_path: str, api_url: str = "http://localhost:8000"):
    """Analyze car condition from image file."""

    url = f"{api_url}/analyze"

    with open(image_path, 'rb') as image_file:
        files = {'file': image_file}
        response = requests.post(url, files=files)

    if response.status_code == 200:
        return response.json()
    else:
        raise Exception(f"API Error {response.status_code}: {response.text}")

# Usage example
try:
    result = analyze_car_photo("my_car_photo.jpg")

    print(f"Cleanliness: {result['cleanliness']['prediction']} "
          f"({result['cleanliness']['confidence']:.2%})")
    print(f"Damage: {result['damage']['prediction']} "
          f"({result['damage']['confidence']:.2%})")

    for recommendation in result['recommendations']:
        print(f"💡 {recommendation}")

except Exception as e:
    print(f"Error: {e}")
```

### JavaScript/Node.js Client

```javascript
const FormData = require("form-data");
const fs = require("fs");
const axios = require("axios");

async function analyzeCarPhoto(imagePath, apiUrl = "http://localhost:8000") {
    const form = new FormData();
    form.append("file", fs.createReadStream(imagePath));

    try {
        const response = await axios.post(`${apiUrl}/analyze`, form, {
            headers: form.getHeaders(),
        });

        return response.data;
    } catch (error) {
        throw new Error(`API Error: ${error.response?.data?.detail || error.message}`);
    }
}

// Usage example
(async () => {
    try {
        const result = await analyzeCarPhoto("my_car_photo.jpg");

        console.log(`Cleanliness: ${result.cleanliness.prediction} (${(result.cleanliness.confidence * 100).toFixed(1)}%)`);
        console.log(`Damage: ${result.damage.prediction} (${(result.damage.confidence * 100).toFixed(1)}%)`);

        result.recommendations.forEach((rec) => console.log(`💡 ${rec}`));
    } catch (error) {
        console.error(`Error: ${error.message}`);
    }
})();
```

### curl Command Line

```bash
# Basic analysis
curl -X POST "http://localhost:8000/analyze" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@car_photo.jpg"

# Pretty formatted output
curl -X POST "http://localhost:8000/analyze" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@car_photo.jpg" | jq '.'

# Health check
curl -X GET "http://localhost:8000/health" | jq '.'
```

### Mobile App Integration (React Native)

```javascript
const analyzeCarPhoto = async (imageUri) => {
    const formData = new FormData();
    formData.append("file", {
        uri: imageUri,
        type: "image/jpeg",
        name: "car_photo.jpg",
    });

    try {
        const response = await fetch("http://your-api-server.com/analyze", {
            method: "POST",
            body: formData,
            headers: {
                "Content-Type": "multipart/form-data",
            },
        });

        const result = await response.json();

        if (response.ok) {
            return result;
        } else {
            throw new Error(result.detail || "Analysis failed");
        }
    } catch (error) {
        console.error("Car analysis error:", error);
        throw error;
    }
};

// Usage in React Native component
const handleImageAnalysis = async (imageUri) => {
    setLoading(true);
    try {
        const analysis = await analyzeCarPhoto(imageUri);

        // Update UI with results
        setCleanlinessResult(analysis.cleanliness);
        setDamageResult(analysis.damage);
        setRecommendations(analysis.recommendations);
    } catch (error) {
        Alert.alert("Error", error.message);
    } finally {
        setLoading(false);
    }
};
```

## 🏢 Enterprise Integration

### Batch Processing

```python
import asyncio
import aiohttp
import aiofiles
from pathlib import Path

async def analyze_car_batch(image_paths: list, api_url: str = "http://localhost:8000"):
    """Analyze multiple car images concurrently."""

    async def analyze_single(session, image_path):
        async with aiofiles.open(image_path, 'rb') as f:
            data = aiohttp.FormData()
            data.add_field('file', await f.read(), filename=Path(image_path).name)

            async with session.post(f"{api_url}/analyze", data=data) as response:
                if response.status == 200:
                    result = await response.json()
                    return {'image': image_path, 'result': result, 'error': None}
                else:
                    error = await response.text()
                    return {'image': image_path, 'result': None, 'error': error}

    async with aiohttp.ClientSession() as session:
        tasks = [analyze_single(session, img_path) for img_path in image_paths]
        results = await asyncio.gather(*tasks)

    return results

# Usage
image_files = ['car1.jpg', 'car2.jpg', 'car3.jpg']
batch_results = asyncio.run(analyze_car_batch(image_files))

for result in batch_results:
    if result['error']:
        print(f"❌ {result['image']}: {result['error']}")
    else:
        analysis = result['result']
        print(f"✅ {result['image']}: {analysis['cleanliness']['prediction']}, {analysis['damage']['prediction']}")
```

### Database Integration

```python
import sqlite3
import json
from datetime import datetime

class CarAnalysisDB:
    def __init__(self, db_path: str = "car_analysis.db"):
        self.db_path = db_path
        self.init_database()

    def init_database(self):
        """Initialize database schema."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS car_analysis (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                driver_id TEXT NOT NULL,
                image_path TEXT NOT NULL,
                cleanliness_prediction TEXT NOT NULL,
                cleanliness_confidence REAL NOT NULL,
                damage_prediction TEXT NOT NULL,
                damage_confidence REAL NOT NULL,
                overall_confidence REAL NOT NULL,
                recommendations TEXT,
                processing_time_ms REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        conn.commit()
        conn.close()

    def store_analysis(self, driver_id: str, image_path: str, analysis_result: dict):
        """Store analysis result in database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO car_analysis (
                driver_id, image_path,
                cleanliness_prediction, cleanliness_confidence,
                damage_prediction, damage_confidence,
                overall_confidence, recommendations, processing_time_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            driver_id, image_path,
            analysis_result['cleanliness']['prediction'],
            analysis_result['cleanliness']['confidence'],
            analysis_result['damage']['prediction'],
            analysis_result['damage']['confidence'],
            analysis_result['overall_confidence'],
            json.dumps(analysis_result['recommendations']),
            analysis_result['processing_time_ms']
        ))

        conn.commit()
        conn.close()

    def get_driver_history(self, driver_id: str, limit: int = 10):
        """Get analysis history for a driver."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            SELECT * FROM car_analysis
            WHERE driver_id = ?
            ORDER BY created_at DESC
            LIMIT ?
        ''', (driver_id, limit))

        results = cursor.fetchall()
        conn.close()

        return results

# Usage
db = CarAnalysisDB()

# After getting analysis result
analysis_result = analyze_car_photo("driver_photo.jpg")
db.store_analysis("driver_123", "driver_photo.jpg", analysis_result)

# Get driver history
history = db.get_driver_history("driver_123")
```

## 🎯 Use Case Scenarios

### 1. Driver Onboarding

```python
def validate_driver_car(driver_id: str, car_photos: list):
    """Validate car condition during driver registration."""

    validation_results = []

    for photo_path in car_photos:
        result = analyze_car_photo(photo_path)

        # Business logic for validation
        is_acceptable = (
            result['damage']['prediction'] == 'intact' and
            result['damage']['confidence'] > 0.7 and
            result['overall_confidence'] > 0.6
        )

        validation_results.append({
            'photo': photo_path,
            'acceptable': is_acceptable,
            'reason': get_rejection_reason(result) if not is_acceptable else None,
            'analysis': result
        })

    return validation_results

def get_rejection_reason(analysis_result):
    """Generate human-readable rejection reason."""
    damage = analysis_result['damage']

    if damage['prediction'] == 'damaged' and damage['confidence'] > 0.8:
        return "Vehicle shows signs of significant damage"
    elif analysis_result['overall_confidence'] < 0.6:
        return "Image quality too low for accurate assessment"
    else:
        return "Vehicle condition does not meet minimum standards"
```

### 2. Periodic Car Inspections

```python
from datetime import datetime, timedelta

def schedule_car_inspection(driver_id: str, last_inspection_date: datetime):
    """Determine if car needs re-inspection."""

    days_since_inspection = (datetime.now() - last_inspection_date).days

    # Business rules
    if days_since_inspection > 30:
        return {
            'inspection_required': True,
            'priority': 'high',
            'reason': 'Monthly inspection overdue'
        }
    elif days_since_inspection > 21:
        return {
            'inspection_required': True,
            'priority': 'medium',
            'reason': 'Monthly inspection due soon'
        }
    else:
        return {
            'inspection_required': False,
            'next_due_date': last_inspection_date + timedelta(days=30)
        }

def process_inspection_photo(driver_id: str, photo_path: str):
    """Process inspection photo and update driver status."""

    analysis = analyze_car_photo(photo_path)

    # Determine driver status based on analysis
    if (analysis['cleanliness']['prediction'] == 'clean' and
        analysis['damage']['prediction'] == 'intact' and
        analysis['overall_confidence'] > 0.7):

        status = 'approved'
        message = "Vehicle inspection passed"
    else:
        status = 'needs_attention'
        message = "Vehicle requires attention before next ride"

    # Update driver status in your system
    update_driver_status(driver_id, status, analysis, message)

    return {
        'status': status,
        'message': message,
        'analysis': analysis,
        'recommendations': analysis['recommendations']
    }
```

### 3. Real-time Passenger Safety

```python
def assess_ride_safety(ride_request_id: str, driver_id: str, recent_photo_path: str):
    """Assess car condition for passenger safety before ride confirmation."""

    analysis = analyze_car_photo(recent_photo_path)

    # Safety scoring
    safety_score = calculate_safety_score(analysis)

    if safety_score >= 80:
        return {
            'ride_approved': True,
            'safety_score': safety_score,
            'passenger_message': "Vehicle is in good condition",
            'driver_message': None
        }
    elif safety_score >= 60:
        return {
            'ride_approved': True,
            'safety_score': safety_score,
            'passenger_message': "Vehicle condition is acceptable",
            'driver_message': "Consider vehicle maintenance for better ratings"
        }
    else:
        return {
            'ride_approved': False,
            'safety_score': safety_score,
            'passenger_message': "Vehicle condition concerns detected",
            'driver_message': "Please address vehicle condition before accepting rides"
        }

def calculate_safety_score(analysis_result):
    """Calculate safety score based on analysis results."""

    base_score = 50

    # Cleanliness impact
    if analysis_result['cleanliness']['prediction'] == 'clean':
        base_score += 25 * analysis_result['cleanliness']['confidence']

    # Damage impact (more critical for safety)
    if analysis_result['damage']['prediction'] == 'intact':
        base_score += 35 * analysis_result['damage']['confidence']
    else:
        base_score -= 20 * analysis_result['damage']['confidence']

    # Overall confidence impact
    confidence_bonus = analysis_result['overall_confidence'] * 10

    final_score = min(100, max(0, base_score + confidence_bonus))
    return round(final_score)
```

## 🔧 Error Handling

```python
import requests
from requests.exceptions import RequestException, Timeout, ConnectionError

def robust_car_analysis(image_path: str, api_url: str = "http://localhost:8000", max_retries: int = 3):
    """Robust car analysis with error handling and retries."""

    for attempt in range(max_retries):
        try:
            with open(image_path, 'rb') as image_file:
                files = {'file': image_file}
                response = requests.post(
                    f"{api_url}/analyze",
                    files=files,
                    timeout=30
                )

            if response.status_code == 200:
                return {
                    'success': True,
                    'data': response.json(),
                    'error': None
                }
            elif response.status_code == 400:
                # Client error - don't retry
                return {
                    'success': False,
                    'data': None,
                    'error': f"Invalid request: {response.json().get('detail', 'Unknown error')}"
                }
            else:
                # Server error - may retry
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                    continue
                else:
                    return {
                        'success': False,
                        'data': None,
                        'error': f"Server error {response.status_code} after {max_retries} attempts"
                    }

        except Timeout:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            else:
                return {
                    'success': False,
                    'data': None,
                    'error': f"Request timeout after {max_retries} attempts"
                }

        except ConnectionError:
            return {
                'success': False,
                'data': None,
                'error': "Cannot connect to analysis service"
            }

        except FileNotFoundError:
            return {
                'success': False,
                'data': None,
                'error': f"Image file not found: {image_path}"
            }

        except Exception as e:
            return {
                'success': False,
                'data': None,
                'error': f"Unexpected error: {str(e)}"
            }

    return {
        'success': False,
        'data': None,
        'error': f"Analysis failed after {max_retries} attempts"
    }

# Usage with error handling
result = robust_car_analysis("car_photo.jpg")

if result['success']:
    analysis = result['data']
    print(f"✅ Analysis successful: {analysis['cleanliness']['prediction']}")
else:
    print(f"❌ Analysis failed: {result['error']}")
    # Handle error appropriately (log, notify, fallback, etc.)
```

This completes the usage examples. The API is now ready for integration into various applications and workflows!
