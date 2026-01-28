#!/usr/bin/env python3
"""
Тестирование калиброванной модели с разными порогами
"""

import os
import sys
import argparse
from PIL import Image
from torchvision import transforms

# Добавляем корневую директорию в path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from models.calibrated_rust_classifier import create_calibrated_model

def test_calibrated_model(model_path, image_path, dirty_threshold=0.3, damage_threshold=0.6):
    """Тестирует калиброванную модель на одной картинке"""
    
    # Создаем калиброванную модель
    model = create_calibrated_model(model_path, dirty_threshold, damage_threshold)
    
    # Подготавливаем трансформации
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Загружаем и обрабатываем изображение
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(next(model.parameters()).device)
    
    # Получаем предсказание
    results = model.predict_condition_calibrated(image_tensor)
    result = results[0]
    
    print(f"\n🔍 Анализ изображения: {os.path.basename(image_path)}")
    print("=" * 60)
    
    print(f"📊 РЕЗУЛЬТАТ:")
    print(f"   Чистота: {result['cleanliness'].upper()} (confidence: {result['aggregated_probabilities']['clean' if result['cleanliness'] == 'clean' else 'dirty']:.3f})")
    print(f"   Повреждения: {result['damage_status'].upper()} (confidence: {result['aggregated_probabilities']['intact' if result['damage_status'] == 'intact' else 'damaged']:.3f})")
    print(f"   Финальный класс: {result['raw_prediction']}")
    
    print(f"\n🎯 АГРЕГИРОВАННЫЕ ВЕРОЯТНОСТИ:")
    for key, value in result['aggregated_probabilities'].items():
        print(f"   {key}: {value:.3f}")
    
    print(f"\n⚙️  ПОРОГИ И РЕШЕНИЯ:")
    thresh = result['thresholds_applied']
    print(f"   Порог грязи: {thresh['dirty_threshold']} | Превышен: {thresh['dirty_exceeded']}")
    print(f"   Порог повреждений: {thresh['damage_threshold']} | Превышен: {thresh['damage_exceeded']}")
    
    print(f"\n📋 ДЕТАЛЬНЫЕ ВЕРОЯТНОСТИ:")
    for class_name, prob in result['class_probabilities'].items():
        print(f"   {class_name}: {prob:.3f}")
    
    return result

def compare_thresholds(model_path, image_path):
    """Сравнивает результаты с разными порогами"""
    
    # Разные конфигурации порогов
    configs = [
        (0.2, 0.5, "Низкие пороги (чувствительная)"),
        (0.3, 0.6, "Средние пороги (базовая)"),
        (0.4, 0.7, "Высокие пороги (консервативная)"),
        (0.5, 0.8, "Очень высокие пороги (строгая)")
    ]
    
    print(f"\n🔬 СРАВНЕНИЕ ПОРОГОВ для {os.path.basename(image_path)}")
    print("=" * 80)
    
    for dirty_thresh, damage_thresh, description in configs:
        print(f"\n📌 {description}")
        print(f"   Пороги: dirty={dirty_thresh}, damage={damage_thresh}")
        
        try:
            result = test_calibrated_model(model_path, image_path, dirty_thresh, damage_thresh)
            print(f"   Результат: {result['cleanliness']} + {result['damage_status']} = {result['raw_prediction']}")
        except Exception as e:
            print(f"   Ошибка: {e}")

def main():
    parser = argparse.ArgumentParser(description='Тест калиброванной модели')
    parser.add_argument('--model-path', required=True, help='Путь к модели')
    parser.add_argument('--image', required=True, help='Путь к изображению')
    parser.add_argument('--dirty-threshold', type=float, default=0.3, help='Порог для грязи')
    parser.add_argument('--damage-threshold', type=float, default=0.6, help='Порог для повреждений')
    parser.add_argument('--compare', action='store_true', help='Сравнить разные пороги')
    
    args = parser.parse_args()
    
    if args.compare:
        compare_thresholds(args.model_path, args.image)
    else:
        test_calibrated_model(args.model_path, args.image, 
                            args.dirty_threshold, args.damage_threshold)

if __name__ == "__main__":
    main()
