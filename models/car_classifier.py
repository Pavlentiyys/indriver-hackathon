"""
Car Condition Classifier Model

This module contains the neural network model for classifying car conditions
including cleanliness (clean/dirty) and damage (damaged/intact).
"""

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import os
from pathlib import Path
from typing import Dict, Tuple, Union
import logging

logger = logging.getLogger(__name__)


class CarConditionClassifier(nn.Module):
    """
    Multi-task classifier for car condition assessment.
    
    Predicts:
    - Cleanliness: dirty (0) / clean (1) 
    - Damage: damaged (0) / intact (1)
    """
    
    def __init__(self, num_classes_cleanliness=2, num_classes_damage=2):
        super(CarConditionClassifier, self).__init__()
        
        # Используем предобученную ResNet50
        self.backbone = models.resnet50(pretrained=True)
        
        # Убираем последний слой
        self.backbone.fc = nn.Identity()
        
        # Добавляем наши классификаторы
        self.cleanliness_classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes_cleanliness)
        )
        
        self.damage_classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes_damage)
        )
    
    def forward(self, x):
        # Извлекаем признаки
        features = self.backbone(x)
        
        # Получаем предсказания
        cleanliness_pred = self.cleanliness_classifier(features)
        damage_pred = self.damage_classifier(features)
        
        return cleanliness_pred, damage_pred

    def predict(self, image_tensor):
        """
        Предсказание для одного изображения
        """
        self.eval()
        with torch.no_grad():
            cleanliness_pred, damage_pred = self.forward(image_tensor.unsqueeze(0))
            
            # Применяем softmax для получения вероятностей
            cleanliness_probs = torch.softmax(cleanliness_pred, dim=1)
            damage_probs = torch.softmax(damage_pred, dim=1)
            
            # Получаем предсказания
            cleanliness_class = torch.argmax(cleanliness_probs, dim=1).item()
            damage_class = torch.argmax(damage_probs, dim=1).item()
            
            return {
                'cleanliness': {
                    'prediction': 'clean' if cleanliness_class == 1 else 'dirty',
                    'confidence': cleanliness_probs.max().item(),
                    'probabilities': {
                        'dirty': cleanliness_probs[0][0].item(),
                        'clean': cleanliness_probs[0][1].item()
                    }
                },
                'damage': {
                    'prediction': 'intact' if damage_class == 1 else 'damaged',
                    'confidence': damage_probs.max().item(),
                    'probabilities': {
                        'damaged': damage_probs[0][0].item(),
                        'intact': damage_probs[0][1].item()
                    }
                }
            }


def load_trained_model(model_path="./trained_models/best_model.pth"):
    """
    Загружает обученную модель
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = CarConditionClassifier()
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        logger.info(f"✅ Загружена обученная модель из {model_path}")
    else:
        logger.warning(f"⚠️ Файл модели {model_path} не найден, используется неинициализированная модель")
    
    model.to(device)
    return model, device


class CarConditionPredictor:
    """
    Predictor class that handles model loading, preprocessing, and inference.
    """
    
    def __init__(self, model_path: str = None, device: str = None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Initialize model
        self.model = CarConditionClassifier()
        self.model.to(self.device)
        
        # Load model weights if provided
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        else:
            logger.warning("No valid model path provided. Using untrained model.")
            self.model.eval()
        
        # Define image transformations
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        # Class labels
        self.cleanliness_labels = ['dirty', 'clean']  # 0=dirty, 1=clean
        self.damage_labels = ['damaged', 'intact']    # 0=damaged, 1=intact
        
    def load_model(self, model_path: str):
        """Load model weights from file."""
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                # Training checkpoint format
                self.model.load_state_dict(checkpoint['model_state_dict'])
                logger.info(f"Loaded training checkpoint from {model_path}")
                if 'best_val_acc' in checkpoint:
                    logger.info(f"Model validation accuracy: {checkpoint['best_val_acc']:.2f}%")
            else:
                # Direct state dict format
                self.model.load_state_dict(checkpoint)
                logger.info(f"Loaded model state dict from {model_path}")
            
            self.model.eval()
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            logger.warning("Using untrained model instead")
    
    def preprocess_image(self, image: Union[Image.Image, np.ndarray]) -> torch.Tensor:
        """
        Preprocess image for model inference.
        
        Args:
            image: PIL Image or numpy array
            
        Returns:
            Preprocessed tensor ready for model input
        """
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Apply transformations
        tensor = self.transform(image).unsqueeze(0)  # Add batch dimension
        return tensor.to(self.device)
    
    def predict(self, image: Union[Image.Image, np.ndarray]) -> Dict:
        """
        Make prediction on a single image.
        
        Args:
            image: Input image (PIL Image or numpy array)
            
        Returns:
            Dictionary containing predictions and confidence scores
        """
        self.model.eval()
        
        try:
            # Preprocess image
            input_tensor = self.preprocess_image(image)
            
            # Make prediction
            with torch.no_grad():
                cleanliness_pred, damage_pred = self.model(input_tensor)
            
            # Apply softmax to get probabilities
            cleanliness_probs = torch.softmax(cleanliness_pred, dim=1)
            damage_probs = torch.softmax(damage_pred, dim=1)
            
            # Get predictions and confidence scores
            cleanliness_class = torch.argmax(cleanliness_probs, dim=1).item()
            damage_class = torch.argmax(damage_probs, dim=1).item()
            
            cleanliness_confidence = cleanliness_probs[0, cleanliness_class].item()
            damage_confidence = damage_probs[0, damage_class].item()
            
            result = {
                'cleanliness': {
                    'prediction': self.cleanliness_labels[cleanliness_class],
                    'confidence': round(cleanliness_confidence, 4),
                    'probabilities': {
                        'dirty': round(cleanliness_probs[0, 0].item(), 4),
                        'clean': round(cleanliness_probs[0, 1].item(), 4)
                    }
                },
                'damage': {
                    'prediction': self.damage_labels[damage_class],
                    'confidence': round(damage_confidence, 4),
                    'probabilities': {
                        'damaged': round(damage_probs[0, 0].item(), 4),
                        'intact': round(damage_probs[0, 1].item(), 4)
                    }
                },
                'overall_confidence': round((cleanliness_confidence + damage_confidence) / 2, 4)
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            raise
    
    def batch_predict(self, images: list) -> list:
        """
        Make predictions on a batch of images.
        
        Args:
            images: List of images (PIL Images or numpy arrays)
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        for image in images:
            try:
                result = self.predict(image)
                results.append(result)
            except Exception as e:
                logger.error(f"Error predicting image: {e}")
                results.append({
                    'error': str(e),
                    'cleanliness': None,
                    'damage': None
                })
        
        return results


def create_predictor(model_path: str = None) -> CarConditionPredictor:
    """
    Factory function to create a CarConditionPredictor instance.
    
    Args:
        model_path: Path to trained model weights (optional)
        
    Returns:
        CarConditionPredictor instance
    """
    return CarConditionPredictor(model_path=model_path)
