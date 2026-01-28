#!/usr/bin/env python3
"""
Тестирование простой эвристической модели
"""

import os
import sys
from PIL import Image

# Добавляем корневую директорию в path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from models.simple_heuristic_classifier import create_simple_heuristic_predictor

def test_heuristic_model(image_path):
    """Тестирует эвристическую модель на изображении"""
    
    print(f"\n🔍 Тестирование эвристической модели на: {os.path.basename(image_path)}")
    print("=" * 70)
    
    # Создаем модель
    predictor = create_simple_heuristic_predictor()
    
    # Загружаем изображение
    image = Image.open(image_path).convert('RGB')
    
    # Получаем предсказание
    result = predictor.predict(image)
    
    print(f"📊 РЕЗУЛЬТАТ:")
    print(f"   Чистота: {result['cleanliness']['prediction'].upper()} ({result['cleanliness']['confidence']:.1%})")
    print(f"   Повреждения: {result['damage']['prediction'].upper()} ({result['damage']['confidence']:.1%})")
    print(f"   Общая уверенность: {result['overall_confidence']:.1%}")
    
    print(f"\n🎯 ВЕРОЯТНОСТИ:")
    print(f"   Clean: {result['cleanliness']['probabilities']['clean']:.3f}")
    print(f"   Dirty: {result['cleanliness']['probabilities']['dirty']:.3f}")
    print(f"   Intact: {result['damage']['probabilities']['intact']:.3f}")
    print(f"   Damaged: {result['damage']['probabilities']['damaged']:.3f}")
    
    print(f"\n🔬 ДЕТАЛЬНЫЙ АНАЛИЗ ГРЯЗИ:")
    dirt_analysis = result['analysis_details']['dirt_analysis']
    print(f"   Dirt Score: {dirt_analysis['dirt_score']:.3f}")
    print(f"   Brightness: {dirt_analysis['brightness']:.3f}")
    print(f"   Contrast: {dirt_analysis['contrast']:.3f}")
    print(f"   Color Variance: {dirt_analysis['color_variance']:.3f}")
    print(f"   Brightness Variation: {dirt_analysis['brightness_std']:.3f}")
    print(f"   Brown Ratio: {dirt_analysis['brown_ratio']:.3f}")
    print(f"   Gray Ratio: {dirt_analysis['gray_ratio']:.3f}")
    print(f"   Edge Density: {dirt_analysis['edge_density']:.3f}")
    
    print(f"\n⚡ ТРИГГЕРЫ:")
    details = dirt_analysis['analysis_details']
    for key, value in details.items():
        status = "✅" if value else "❌"
        print(f"   {status} {key}: {value}")
    
    return result

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Test heuristic model')
    parser.add_argument('--image', required=True, help='Path to image')
    
    args = parser.parse_args()
    
    if os.path.exists(args.image):
        test_heuristic_model(args.image)
    else:
        print(f"Error: Image {args.image} not found!")
