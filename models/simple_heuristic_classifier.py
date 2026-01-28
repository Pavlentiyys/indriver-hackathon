#!/usr/bin/env python3
"""
Простая эвристическая модель для определения состояния автомобиля
"""

import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from torchvision import transforms

class SimpleHeuristicClassifier:
    """
    Простая эвристическая модель, которая работает по принципу:
    1. Анализирует цветовые характеристики для определения грязи
    2. Использует базовую RustAsDirt модель только для серьезных повреждений
    3. Применяет консервативный подход - лучше недооценить, чем переоценить проблемы
    """
    
    def __init__(self, base_model_path=None):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Загружаем базовую модель только для детекции серьезных случаев
        if base_model_path:
            self.base_model = self._load_base_model(base_model_path)
        else:
            self.base_model = None
            
        # Трансформации для анализа изображений
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Простые трансформации для цветового анализа
        self.color_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])
    
    def _load_base_model(self, model_path):
        """Загружает базовую модель для сложных случаев"""
        try:
            from models.rust_as_dirt_classifier import RustAsDirtClassifier
            
            checkpoint = torch.load(model_path, map_location=self.device)
            model = RustAsDirtClassifier(num_classes=4, dropout_rate=0.5)
            
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            model.to(self.device)
            model.eval()
            return model
        except Exception as e:
            print(f"Warning: Could not load base model: {e}")
            return None
    
    def _analyze_dirt_heuristics(self, image):
        """Анализирует изображение на предмет грязи используя улучшенные эвристики"""
        
        # Конвертируем в RGB array
        img_tensor = self.color_transform(image)
        img_array = img_tensor.permute(1, 2, 0).numpy()
        
        # Анализ 1: Средняя яркость (грязные машины обычно темнее)
        brightness = np.mean(img_array)
        
        # Анализ 2: Контрастность (грязь снижает контраст)
        contrast = np.std(img_array)
        
        # Анализ 3: Цветовое разнообразие (грязь делает цвета тусклыми)
        color_variance = np.var(img_array, axis=(0, 1)).mean()
        
        # Анализ 4: Детекция пятен и неоднородности
        # Разделяем изображение на сегменты и анализируем различия
        h, w = img_array.shape[:2]
        segment_size = 32
        brightness_variations = []
        
        for i in range(0, h-segment_size, segment_size):
            for j in range(0, w-segment_size, segment_size):
                segment = img_array[i:i+segment_size, j:j+segment_size]
                segment_brightness = np.mean(segment)
                brightness_variations.append(segment_brightness)
        
        # Стандартное отклонение яркости по сегментам (высокое = пятнистость)
        brightness_std = np.std(brightness_variations) if brightness_variations else 0
        
        # Анализ 5: Детекция коричневых и серых оттенков
        rgb_image = np.array(image.resize((224, 224)))
        
        # Проверяем соотношение каналов для детекции грязи
        r, g, b = rgb_image[:,:,0], rgb_image[:,:,1], rgb_image[:,:,2]
        
        # Грязь часто имеет коричневатый оттенок (R > G > B)
        brown_condition = (r > g) & (g > b) & (r > 100)
        brown_ratio = np.sum(brown_condition) / (rgb_image.shape[0] * rgb_image.shape[1])
        
        # Серые/пыльные участки (каналы примерно равны, но низкие значения)
        gray_condition = (np.abs(r - g) < 30) & (np.abs(g - b) < 30) & (r < 150)
        gray_ratio = np.sum(gray_condition) / (rgb_image.shape[0] * rgb_image.shape[1])
        
        # Анализ 6: Детекция текстуры (грязь создает неровную текстуру)
        gray_img = np.mean(rgb_image, axis=2)
        
        # Простая детекция краев без scipy
        try:
            from scipy import ndimage
            edges = ndimage.sobel(gray_img)
            edge_density = np.mean(edges > 10)
        except ImportError:
            # Fallback: простая детекция краев через градиенты
            grad_x = np.abs(np.diff(gray_img, axis=1))
            grad_y = np.abs(np.diff(gray_img, axis=0))
            edges = np.zeros_like(gray_img)
            edges[:, :-1] += grad_x
            edges[:-1, :] += grad_y
            edge_density = np.mean(edges > 20)
        
        # УЛУЧШЕННАЯ СИСТЕМА СКОРИНГА
        dirt_score = 0.0
        
        # Яркость (более агрессивные пороги)
        if brightness < 0.45:  # Снижен порог
            dirt_score += 0.4
        elif brightness < 0.55:
            dirt_score += 0.2
            
        # Низкий контраст (признак загрязнения)
        if contrast < 0.2:
            dirt_score += 0.3
        elif contrast < 0.25:
            dirt_score += 0.15
            
        # Низкое цветовое разнообразие
        if color_variance < 0.03:
            dirt_score += 0.25
        elif color_variance < 0.05:
            dirt_score += 0.1
            
        # Высокая пятнистость (неравномерность яркости)
        if brightness_std > 0.15:  # Высокая вариация = пятна
            dirt_score += 0.4
        elif brightness_std > 0.1:
            dirt_score += 0.2
            
        # Коричневые оттенки (грязь)
        if brown_ratio > 0.1:  # Снижен порог
            dirt_score += 0.5
        elif brown_ratio > 0.05:
            dirt_score += 0.25
            
        # Серые/пыльные участки
        if gray_ratio > 0.3:  # Много серых участков
            dirt_score += 0.3
        elif gray_ratio > 0.2:
            dirt_score += 0.15
            
        # Высокая плотность краев (текстурированная поверхность от грязи)
        if edge_density > 0.15:
            dirt_score += 0.2
        
        return {
            'dirt_score': min(dirt_score, 1.0),
            'brightness': brightness,
            'contrast': contrast,
            'color_variance': color_variance,
            'brightness_std': brightness_std,
            'brown_ratio': brown_ratio,
            'gray_ratio': gray_ratio,
            'edge_density': edge_density,
            'analysis_details': {
                'brightness_threshold': brightness < 0.45,
                'low_contrast': contrast < 0.2,
                'high_variation': brightness_std > 0.15,
                'brown_detected': brown_ratio > 0.1,
                'gray_detected': gray_ratio > 0.3
            }
        }
    
    def _analyze_damage_heuristics(self, image):
        """Простой анализ повреждений"""
        
        # Если есть базовая модель, используем её для серьезных случаев
        if self.base_model:
            img_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                predictions = self.base_model.predict_condition(img_tensor)
                result = predictions[0]
                
                # Используем только очень уверенные предсказания повреждений
                damaged_prob = (result['class_probabilities']['clean_damaged'] + 
                              result['class_probabilities']['dirty_damaged'])
                
                if damaged_prob > 0.8:  # Очень высокий порог
                    return {'damage_score': damaged_prob, 'source': 'neural_network'}
        
        # Простая эвристика: считаем машину целой по умолчанию
        return {'damage_score': 0.1, 'source': 'heuristic_conservative'}
    
    def predict(self, image):
        """Главная функция предсказания"""
        
        # Анализируем грязь
        dirt_analysis = self._analyze_dirt_heuristics(image)
        
        # Анализируем повреждения  
        damage_analysis = self._analyze_damage_heuristics(image)
        
        # Принимаем более чувствительные решения
        is_dirty = dirt_analysis['dirt_score'] > 0.4  # Снижен порог для грязи  
        is_damaged = damage_analysis['damage_score'] > 0.7  # Высокий порог для повреждений
        
        # Формируем результат
        cleanliness = 'dirty' if is_dirty else 'clean'
        damage_status = 'damaged' if is_damaged else 'intact'
        
        # Рассчитываем уверенность
        clean_confidence = 1.0 - dirt_analysis['dirt_score']
        dirty_confidence = dirt_analysis['dirt_score']
        intact_confidence = 1.0 - damage_analysis['damage_score']
        damaged_confidence = damage_analysis['damage_score']
        
        return {
            'cleanliness': {
                'prediction': cleanliness,
                'confidence': float(clean_confidence if cleanliness == 'clean' else dirty_confidence),
                'probabilities': {
                    'clean': float(clean_confidence),
                    'dirty': float(dirty_confidence)
                }
            },
            'damage': {
                'prediction': damage_status,
                'confidence': float(intact_confidence if damage_status == 'intact' else damaged_confidence),
                'probabilities': {
                    'intact': float(intact_confidence),
                    'damaged': float(damaged_confidence)
                }
            },
            'overall_confidence': float((clean_confidence + intact_confidence) / 2),
            'analysis_details': {
                'dirt_analysis': dirt_analysis,
                'damage_analysis': damage_analysis,
                'conservative_approach': True
            }
        }

def create_simple_heuristic_predictor(base_model_path=None):
    """Создает простой эвристический предиктор"""
    return SimpleHeuristicClassifier(base_model_path)

if __name__ == "__main__":
    # Тестируем простую модель
    predictor = create_simple_heuristic_predictor()
    print("Простая эвристическая модель создана!")
    print("Принцип работы: консервативный подход с высокими порогами")
