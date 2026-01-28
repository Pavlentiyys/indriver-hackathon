"""
Image processing utilities for car condition assessment.
"""

import io
import cv2
import numpy as np
from PIL import Image, ImageOps
from typing import Union, Tuple, Optional
import base64
import logging

logger = logging.getLogger(__name__)


class ImageProcessor:
    """
    Handles image preprocessing, validation, and enhancement for car condition analysis.
    """
    
    # Supported image formats
    SUPPORTED_FORMATS = {'JPEG', 'JPG', 'PNG', 'BMP', 'TIFF', 'WEBP'}
    
    # Image size constraints
    MIN_SIZE = (100, 100)  # Minimum width, height
    MAX_SIZE = (4096, 4096)  # Maximum width, height
    MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
    
    def __init__(self):
        pass
    
    def validate_image(self, image_data: bytes) -> Tuple[bool, str]:
        """
        Validate image data and format.
        
        Args:
            image_data: Raw image bytes
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        try:
            # Check file size
            if len(image_data) > self.MAX_FILE_SIZE:
                return False, f"File size too large. Maximum allowed: {self.MAX_FILE_SIZE // (1024*1024)}MB"
            
            # Try to open image
            image = Image.open(io.BytesIO(image_data))
            
            # Check format
            if image.format not in self.SUPPORTED_FORMATS:
                return False, f"Unsupported format: {image.format}. Supported: {', '.join(self.SUPPORTED_FORMATS)}"
            
            # Check dimensions
            width, height = image.size
            if width < self.MIN_SIZE[0] or height < self.MIN_SIZE[1]:
                return False, f"Image too small. Minimum size: {self.MIN_SIZE[0]}x{self.MIN_SIZE[1]}"
            
            if width > self.MAX_SIZE[0] or height > self.MAX_SIZE[1]:
                return False, f"Image too large. Maximum size: {self.MAX_SIZE[0]}x{self.MAX_SIZE[1]}"
            
            return True, "Valid image"
            
        except Exception as e:
            return False, f"Invalid image data: {str(e)}"
    
    def load_image_from_bytes(self, image_data: bytes) -> Image.Image:
        """
        Load PIL Image from bytes data.
        
        Args:
            image_data: Raw image bytes
            
        Returns:
            PIL Image object
        """
        return Image.open(io.BytesIO(image_data))
    
    def load_image_from_base64(self, base64_string: str) -> Image.Image:
        """
        Load PIL Image from base64 string.
        
        Args:
            base64_string: Base64 encoded image
            
        Returns:
            PIL Image object
        """
        # Remove data URL prefix if present
        if ',' in base64_string:
            base64_string = base64_string.split(',')[1]
        
        image_data = base64.b64decode(base64_string)
        return self.load_image_from_bytes(image_data)
    
    def preprocess_image(self, image: Image.Image, 
                        target_size: Tuple[int, int] = (224, 224),
                        enhance: bool = True) -> Image.Image:
        """
        Preprocess image for model inference.
        
        Args:
            image: PIL Image
            target_size: Target dimensions for resizing
            enhance: Whether to apply image enhancement
            
        Returns:
            Preprocessed PIL Image
        """
        try:
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Auto-orient based on EXIF data
            image = ImageOps.exif_transpose(image)
            
            # Apply enhancement if requested
            if enhance:
                image = self._enhance_image(image)
            
            # Resize while maintaining aspect ratio
            image = self._smart_resize(image, target_size)
            
            return image
            
        except Exception as e:
            logger.error(f"Error preprocessing image: {e}")
            raise
    
    def _enhance_image(self, image: Image.Image) -> Image.Image:
        """
        Apply image enhancement techniques.
        
        Args:
            image: PIL Image
            
        Returns:
            Enhanced PIL Image
        """
        # Convert to OpenCV format
        cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        lab = cv2.cvtColor(cv_image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        # Slight sharpening
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        sharpened = cv2.filter2D(enhanced, -1, kernel * 0.1)
        enhanced = cv2.addWeighted(enhanced, 0.8, sharpened, 0.2, 0)
        
        # Convert back to PIL
        enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
        return Image.fromarray(enhanced_rgb)
    
    def _smart_resize(self, image: Image.Image, 
                     target_size: Tuple[int, int]) -> Image.Image:
        """
        Resize image while maintaining aspect ratio and centering.
        
        Args:
            image: PIL Image
            target_size: Target dimensions (width, height)
            
        Returns:
            Resized PIL Image
        """
        # Calculate aspect ratios
        img_ratio = image.width / image.height
        target_ratio = target_size[0] / target_size[1]
        
        if img_ratio > target_ratio:
            # Image is wider than target
            new_width = target_size[0]
            new_height = int(target_size[0] / img_ratio)
        else:
            # Image is taller than target
            new_height = target_size[1]
            new_width = int(target_size[1] * img_ratio)
        
        # Resize image
        resized = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # Create new image with target size and paste resized image in center
        result = Image.new('RGB', target_size, (0, 0, 0))
        x_offset = (target_size[0] - new_width) // 2
        y_offset = (target_size[1] - new_height) // 2
        result.paste(resized, (x_offset, y_offset))
        
        return result
    
    def image_to_base64(self, image: Image.Image, format: str = 'JPEG') -> str:
        """
        Convert PIL Image to base64 string.
        
        Args:
            image: PIL Image
            format: Output format
            
        Returns:
            Base64 encoded image string
        """
        buffer = io.BytesIO()
        image.save(buffer, format=format)
        img_str = base64.b64encode(buffer.getvalue()).decode()
        return img_str
    
    def detect_car_in_image(self, image: Image.Image) -> Tuple[bool, float]:
        """
        Simple car detection to validate that the image contains a vehicle.
        This is a placeholder for more sophisticated detection.
        
        Args:
            image: PIL Image
            
        Returns:
            Tuple of (contains_car, confidence)
        """
        # For demo purposes, we'll do a simple analysis
        # In production, you'd use a proper object detection model
        
        # Convert to grayscale for analysis
        gray = image.convert('L')
        gray_array = np.array(gray)
        
        # Simple heuristics based on image characteristics
        # Check for typical car shapes and patterns
        edges = cv2.Canny(gray_array, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        # Check for horizontal lines (typical in car images)
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        horizontal_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, horizontal_kernel)
        horizontal_density = np.sum(horizontal_lines > 0) / horizontal_lines.size
        
        # Simple scoring
        car_score = (edge_density * 10 + horizontal_density * 20)
        confidence = min(0.95, max(0.3, car_score))
        contains_car = car_score > 0.1
        
        return contains_car, confidence


def create_image_processor() -> ImageProcessor:
    """Factory function to create ImageProcessor instance."""
    return ImageProcessor()
