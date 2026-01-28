"""
Улучшенный предиктор с тест-тайм аугментацией и лучшей предобработкой
"""
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import os
from typing import Dict, Union, List
import logging

logger = logging.getLogger(__name__)

class ImprovedCarConditionPredictor:
    """
    Улучшенный предиктор с тест-тайм аугментацией
    """
    
    def __init__(self, model_path: str = None, device: str = None, use_tta: bool = True):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_tta = use_tta
        logger.info(f"Using device: {self.device}")
        
        # Пытаемся загрузить улучшенную модель, если не получается - стандартную
        try:
            from scripts.train_improved_model import ImprovedCarConditionClassifier
            self.model = ImprovedCarConditionClassifier()
            model_type = "improved"
        except:
            from models.car_classifier import CarConditionClassifier
            self.model = CarConditionClassifier() 
            model_type = "standard"
            
        self.model.to(self.device)
        
        # Загружаем веса модели
        if model_path and os.path.exists(model_path):
            self.load_model(model_path, model_type)
        else:
            logger.warning("No valid model path provided. Using untrained model.")
            self.model.eval()
        
        # Базовая трансформация
        self.base_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        # Тест-тайм аугментации для лучшего качества
        self.tta_transforms = [
            # Оригинальное изображение
            transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]),
            # Горизонтальный flip
            transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.CenterCrop(224),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]),
            # Увеличенный размер с crop
            transforms.Compose([
                transforms.Resize((288, 288)),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]),
            # Более консервативный resize
            transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]),
        ]
        
        # Лейблы классов
        self.cleanliness_labels = ['dirty', 'clean']  # 0=dirty, 1=clean
        self.damage_labels = ['damaged', 'intact']    # 0=damaged, 1=intact
        
    def load_model(self, model_path: str, model_type: str = "standard"):
        """Загружает веса модели"""
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
                logger.info(f"Loaded {model_type} training checkpoint from {model_path}")
            else:
                self.model.load_state_dict(checkpoint)
                logger.info(f"Loaded {model_type} model state dict from {model_path}")
            
            self.model.eval()
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            logger.warning("Using untrained model instead")
    
    def preprocess_image(self, image: Union[Image.Image, np.ndarray]) -> torch.Tensor:
        """Предобработка изображения"""
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        tensor = self.base_transform(image).unsqueeze(0)
        return tensor.to(self.device)
    
    def predict_single(self, image_tensor: torch.Tensor) -> Dict:
        """Предсказание для одного изображения"""
        self.model.eval()
        with torch.no_grad():
            cleanliness_pred, damage_pred = self.model(image_tensor)
            
            # Применяем softmax
            cleanliness_probs = torch.softmax(cleanliness_pred, dim=1)
            damage_probs = torch.softmax(damage_pred, dim=1)
            
            return cleanliness_probs, damage_probs
    
    def predict_with_tta(self, image: Image.Image) -> Dict:
        """Предсказание с тест-тайм аугментацией"""
        if not self.use_tta:
            tensor = self.preprocess_image(image)
            cleanliness_probs, damage_probs = self.predict_single(tensor)
        else:
            all_cleanliness_probs = []
            all_damage_probs = []
            
            # Применяем все трансформации
            for transform in self.tta_transforms:
                tensor = transform(image).unsqueeze(0).to(self.device)
                clean_probs, damage_probs = self.predict_single(tensor)
                all_cleanliness_probs.append(clean_probs)
                all_damage_probs.append(damage_probs)
            
            # Усредняем результаты
            cleanliness_probs = torch.mean(torch.stack(all_cleanliness_probs), dim=0)
            damage_probs = torch.mean(torch.stack(all_damage_probs), dim=0)
        
        # Получаем финальные предсказания
        cleanliness_class = torch.argmax(cleanliness_probs, dim=1).item()
        damage_class = torch.argmax(damage_probs, dim=1).item()
        
        # Применяем пороги для более консервативных предсказаний
        clean_confidence = cleanliness_probs[0][1].item()
        dirty_confidence = cleanliness_probs[0][0].item()
        
        # Если уверенность низкая, делаем более консервативные предсказания
        if max(clean_confidence, dirty_confidence) < 0.7:
            # Если не уверены в чистоте, склоняемся к "грязное"
            if abs(clean_confidence - dirty_confidence) < 0.3:
                cleanliness_class = 0  # dirty
                cleanliness_probs[0][0] = 0.6
                cleanliness_probs[0][1] = 0.4
        
        intact_confidence = damage_probs[0][1].item()
        damaged_confidence = damage_probs[0][0].item()
        
        if max(intact_confidence, damaged_confidence) < 0.7:
            # Если не уверены в повреждениях, склоняемся к "поврежденное"
            if abs(intact_confidence - damaged_confidence) < 0.3:
                damage_class = 0  # damaged
                damage_probs[0][0] = 0.6
                damage_probs[0][1] = 0.4
        
        return {
            'cleanliness': {
                'prediction': self.cleanliness_labels[cleanliness_class],
                'confidence': cleanliness_probs.max().item(),
                'probabilities': {
                    'dirty': cleanliness_probs[0][0].item(),
                    'clean': cleanliness_probs[0][1].item()
                }
            },
            'damage': {
                'prediction': self.damage_labels[damage_class],
                'confidence': damage_probs.max().item(),
                'probabilities': {
                    'damaged': damage_probs[0][0].item(),
                    'intact': damage_probs[0][1].item()
                }
            }
        }
    
    def predict(self, image: Union[Image.Image, np.ndarray]) -> Dict:
        """Основной метод предсказания"""
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        return self.predict_with_tta(image)
