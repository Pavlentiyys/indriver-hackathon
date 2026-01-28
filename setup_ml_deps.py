#!/usr/bin/env python3
"""
Установка дополнительных зависимостей для машинного обучения
"""

import subprocess
import sys
from pathlib import Path

def run_command(command, description):
    """Выполняет команду в терминале"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, 
                              capture_output=True, text=True)
        print(f"✅ {description} - готово!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Ошибка при {description}:")
        print(f"   {e.stderr}")
        return False

def main():
    print("🚀 Установка зависимостей для машинного обучения")
    print("=" * 50)
    
    # Проверяем, что мы в правильной директории
    if not Path("pyproject.toml").exists():
        print("❌ Файл pyproject.toml не найден!")
        print("   Убедитесь, что вы находитесь в корне проекта")
        return
    
    # Обновляем uv до последней версии
    if not run_command("uv self update", "Обновление uv"):
        print("⚠️ Не удалось обновить uv, продолжаем...")
    
    # Устанавливаем основные зависимости
    commands = [
        ("uv pip install --group default", "Установка основных зависимостей"),
        ("uv pip install matplotlib seaborn", "Установка библиотек для визуализации"),
        ("uv pip install roboflow", "Установка RoboFlow SDK"),
    ]
    
    success_count = 0
    for command, description in commands:
        if run_command(command, description):
            success_count += 1
    
    print(f"\n📊 Результат: {success_count}/{len(commands)} команд выполнено успешно")
    
    if success_count == len(commands):
        print("\n🎉 Все зависимости установлены!")
        print("\n📋 Следующие шаги:")
        print("   1. Получите API ключ от RoboFlow")
        print("   2. Загрузите датасет: python scripts/download_roboflow_dataset.py")
        print("   3. Обучите модель: python scripts/train_car_classifier.py")
        print("   4. Протестируйте: python scripts/test_model.py")
        print("\n📖 Подробная инструкция в файле TRAINING_GUIDE.md")
    else:
        print("\n⚠️ Некоторые зависимости не установились")
        print("   Попробуйте установить их вручную:")
        print("   uv pip install matplotlib seaborn roboflow")

if __name__ == "__main__":
    main()
