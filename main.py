"""
inDrive Car Condition Assessment API

This FastAPI application provides endpoints for analyzing car condition from photos.
It uses a neural network to classify cars as clean/dirty and intact/damaged.
"""

import os
import logging
import traceback
from datetime import datetime
from typing import Dict, List, Optional

import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from models import create_predictor, CarConditionPredictor
from models.simple_heuristic_classifier import create_simple_heuristic_predictor
from utils import create_image_processor, ImageProcessor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="inDrive Car Condition Assessment API",
    description="AI-powered car condition assessment for enhanced safety and trust",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
predictor: Optional[CarConditionPredictor] = None
image_processor: Optional[ImageProcessor] = None


# Pydantic models for API responses
class CleanlinessResult(BaseModel):
    prediction: str = Field(..., description="clean or dirty")
    confidence: float = Field(..., description="Confidence score (0-1)")
    probabilities: Dict[str, float] = Field(..., description="Class probabilities")


class DamageResult(BaseModel):
    prediction: str = Field(..., description="intact or damaged")
    confidence: float = Field(..., description="Confidence score (0-1)")
    probabilities: Dict[str, float] = Field(..., description="Class probabilities")


class CarConditionResponse(BaseModel):
    cleanliness: CleanlinessResult
    damage: DamageResult
    overall_confidence: float = Field(..., description="Overall prediction confidence")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    timestamp: str = Field(..., description="Prediction timestamp")
    recommendations: List[str] = Field(..., description="Recommendations based on results")


class HealthResponse(BaseModel):
    status: str
    message: str
    timestamp: str
    model_loaded: bool
    version: str


class ErrorResponse(BaseModel):
    error: str
    detail: str
    timestamp: str


@app.on_event("startup")
async def startup_event():
    """Initialize models and components on startup."""
    global predictor, image_processor
    
    try:
        logger.info("Initializing car condition predictor...")
        # Загружаем простую эвристическую модель
        model_path = "./trained_models_rust_as_dirt/best_model.pth"  
        if os.path.exists(model_path):
            logger.info(f"Loading simple heuristic classifier with base model from {model_path}")
            predictor = create_simple_heuristic_predictor(base_model_path=model_path)
        else:
            logger.info("Loading simple heuristic classifier without base model")
            predictor = create_simple_heuristic_predictor()
        
        logger.info("Initializing image processor...")
        image_processor = create_image_processor()
        
        logger.info("API startup completed successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize models: {e}")
        logger.error(traceback.format_exc())
        raise


def get_predictor() -> CarConditionPredictor:
    """Dependency to get predictor instance."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not initialized")
    return predictor


def get_image_processor() -> ImageProcessor:
    """Dependency to get image processor instance."""
    if image_processor is None:
        raise HTTPException(status_code=503, detail="Image processor not initialized")
    return image_processor


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the demo interface."""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>inDrive Car Condition Assessment</title>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
            body { font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; }
            .header { text-align: center; color: #2c3e50; margin-bottom: 30px; }
            .upload-area { border: 2px dashed #3498db; border-radius: 10px; padding: 40px; text-align: center; margin: 20px 0; }
            .upload-area:hover { background-color: #f8f9fa; }
            .result { background: #f8f9fa; border-radius: 10px; padding: 20px; margin: 20px 0; }
            .prediction { display: inline-block; margin: 10px; padding: 10px 20px; border-radius: 5px; }
            .clean { background-color: #d4edda; color: #155724; }
            .dirty { background-color: #f8d7da; color: #721c24; }
            .intact { background-color: #d1ecf1; color: #0c5460; }
            .damaged { background-color: #f8d7da; color: #721c24; }
            .confidence { font-weight: bold; }
            #preview { max-width: 100%; max-height: 300px; margin: 20px 0; border-radius: 10px; }
            .button { background: #3498db; color: white; padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer; }
            .button:hover { background: #2980b9; }
            .loading { display: none; text-align: center; }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🚗 inDrive Car Condition Assessment</h1>
            <p>Upload a car photo to analyze its condition</p>
        </div>
        
        <div class="upload-area" onclick="document.getElementById('fileInput').click()">
            <p>📷 Click here or drag & drop a car image</p>
            <input type="file" id="fileInput" accept="image/*" style="display: none;" onchange="handleFileSelect(event)">
        </div>
        
        <img id="preview" style="display: none;">
        
        <div class="loading" id="loading">
            <p>🔄 Analyzing image...</p>
        </div>
        
        <div id="result" style="display: none;"></div>
        
        <script>
            function handleFileSelect(event) {
                const file = event.target.files[0];
                if (file) {
                    // Show preview
                    const reader = new FileReader();
                    reader.onload = function(e) {
                        const preview = document.getElementById('preview');
                        preview.src = e.target.result;
                        preview.style.display = 'block';
                    };
                    reader.readAsDataURL(file);
                    
                    // Upload and analyze
                    analyzeImage(file);
                }
            }
            
            async function analyzeImage(file) {
                const loading = document.getElementById('loading');
                const result = document.getElementById('result');
                
                loading.style.display = 'block';
                result.style.display = 'none';
                
                try {
                    const formData = new FormData();
                    formData.append('file', file);
                    
                    const response = await fetch('/analyze', {
                        method: 'POST',
                        body: formData
                    });
                    
                    const data = await response.json();
                    
                    if (response.ok) {
                        displayResult(data);
                    } else {
                        displayError(data.detail || 'Analysis failed');
                    }
                } catch (error) {
                    displayError('Network error: ' + error.message);
                } finally {
                    loading.style.display = 'none';
                }
            }
            
            function displayResult(data) {
                const resultDiv = document.getElementById('result');
                
                const cleanlinessClass = data.cleanliness.prediction;
                const damageClass = data.damage.prediction;
                
                resultDiv.innerHTML = `
                    <div class="result">
                        <h3>🔍 Analysis Results</h3>
                        
                        <div>
                            <span class="prediction ${cleanlinessClass}">
                                🧼 ${cleanlinessClass.toUpperCase()} 
                                <span class="confidence">(${(data.cleanliness.confidence * 100).toFixed(1)}%)</span>
                            </span>
                            
                            <span class="prediction ${damageClass}">
                                🔧 ${damageClass.toUpperCase()} 
                                <span class="confidence">(${(data.damage.confidence * 100).toFixed(1)}%)</span>
                            </span>
                        </div>
                        
                        <p><strong>Overall Confidence:</strong> ${(data.overall_confidence * 100).toFixed(1)}%</p>
                        <p><strong>Processing Time:</strong> ${data.processing_time_ms.toFixed(0)}ms</p>
                        
                        ${data.recommendations.length > 0 ? `
                            <div>
                                <h4>💡 Recommendations:</h4>
                                <ul>
                                    ${data.recommendations.map(rec => `<li>${rec}</li>`).join('')}
                                </ul>
                            </div>
                        ` : ''}
                    </div>
                `;
                
                resultDiv.style.display = 'block';
            }
            
            function displayError(message) {
                const resultDiv = document.getElementById('result');
                resultDiv.innerHTML = `
                    <div class="result" style="background-color: #f8d7da; color: #721c24;">
                        <h3>❌ Error</h3>
                        <p>${message}</p>
                    </div>
                `;
                resultDiv.style.display = 'block';
            }
        </script>
    </body>
    </html>
    """


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        message="Car condition assessment API is running",
        timestamp=datetime.now().isoformat(),
        model_loaded=predictor is not None,
        version="1.0.0"
    )


@app.post("/analyze", response_model=CarConditionResponse)
async def analyze_car_condition(
    file: UploadFile = File(...),
    processor: ImageProcessor = Depends(get_image_processor),
    predictor_instance: CarConditionPredictor = Depends(get_predictor)
):
    """
    Analyze car condition from uploaded image.
    
    Returns predictions for cleanliness (clean/dirty) and damage (intact/damaged).
    """
    start_time = datetime.now()
    
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file type: {file.content_type}. Please upload an image."
            )
        
        # Read image data
        image_data = await file.read()
        
        # Validate image
        is_valid, error_msg = processor.validate_image(image_data)
        if not is_valid:
            raise HTTPException(status_code=400, detail=error_msg)
        
        # Load and preprocess image
        image = processor.load_image_from_bytes(image_data)
        processed_image = processor.preprocess_image(image)
        
        # Check if image contains a car (basic validation)
        contains_car, car_confidence = processor.detect_car_in_image(processed_image)
        if not contains_car:
            logger.warning(f"Image may not contain a car (confidence: {car_confidence:.2f})")
        
        # Make prediction
        prediction_result = predictor_instance.predict(processed_image)
        
        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        # Generate recommendations
        recommendations = generate_recommendations(prediction_result)
        
        return CarConditionResponse(
            cleanliness=CleanlinessResult(**prediction_result['cleanliness']),
            damage=DamageResult(**prediction_result['damage']),
            overall_confidence=prediction_result['overall_confidence'],
            processing_time_ms=processing_time,
            timestamp=datetime.now().isoformat(),
            recommendations=recommendations
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error analyzing image: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error during image analysis: {str(e)}"
        )


def generate_recommendations(prediction_result: Dict) -> List[str]:
    """Generate recommendations based on prediction results."""
    recommendations = []
    
    cleanliness = prediction_result['cleanliness']
    damage = prediction_result['damage']
    
    # Cleanliness recommendations
    if cleanliness['prediction'] == 'dirty':
        if cleanliness['confidence'] > 0.8:
            recommendations.append("🧽 Vehicle requires thorough cleaning before passenger service")
        else:
            recommendations.append("🧼 Consider vehicle cleaning to improve passenger experience")
    
    # Damage recommendations
    if damage['prediction'] == 'damaged':
        if damage['confidence'] > 0.8:
            recommendations.append("⚠️ Vehicle damage detected - inspection recommended before service")
            recommendations.append("🔧 Consider vehicle maintenance to ensure passenger safety")
        else:
            recommendations.append("👀 Minor damage detected - visual inspection recommended")
    
    # Overall recommendations
    if cleanliness['prediction'] == 'clean' and damage['prediction'] == 'intact':
        recommendations.append("✅ Vehicle appears to be in good condition for passenger service")
    
    # Confidence-based recommendations
    overall_confidence = prediction_result['overall_confidence']
    if overall_confidence < 0.7:
        recommendations.append("🤔 Low confidence prediction - manual verification recommended")
    
    return recommendations


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Custom HTTP exception handler."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            detail=f"HTTP {exc.status_code}",
            timestamp=datetime.now().isoformat()
        ).dict()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """General exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    logger.error(traceback.format_exc())
    
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            detail=str(exc),
            timestamp=datetime.now().isoformat()
        ).dict()
    )


if __name__ == "__main__":
    # Configuration
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    debug = os.getenv("DEBUG", "false").lower() == "true"
    
    logger.info(f"Starting inDrive Car Condition Assessment API")
    logger.info(f"Host: {host}, Port: {port}, Debug: {debug}")
    
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=debug,
        access_log=True
    )
