"""
Скрипт для загрузки открытых датасетов из RoboFlow Universe
"""
import os
from roboflow import Roboflow
from pathlib import Path
import argparse

def download_universe_datasets(api_key, base_location="./dataset"):
    """
    Загружает открытые датасеты из RoboFlow Universe
    """
    print(f"🌍 Загружаем датасеты из RoboFlow Universe...")
    
    # Список открытых датасетов
    datasets = [
        {
            "name": "rust-and-scrach",
            "workspace": "seva-at1qy",
            "project": "rust-and-scrach",
            "version": 1,
            "description": "Rust and Scratch detection"
        },
        {
            "name": "car-scratch-and-dent", 
            "workspace": "carpro",
            "project": "car-scratch-and-dent",
            "version": 1,
            "description": "Car Scratch and Dent detection"
        },
        {
            "name": "car-scratch",
            "workspace": "project-kmnth",
            "project": "car-scratch-xgxzs", 
            "version": 1,
            "description": "Car Scratch detection"
        }
    ]
    
    # Инициализируем RoboFlow
    rf = Roboflow(api_key=api_key)
    
    downloaded_datasets = []
    
    for dataset_info in datasets:
        print(f"\n📂 Загружаем: {dataset_info['name']}")
        print(f"   {dataset_info['description']}")
        print(f"   Workspace: {dataset_info['workspace']}")
        print(f"   Project: {dataset_info['project']}")
        
        try:
            # Получаем проект
            project = rf.workspace(dataset_info['workspace']).project(dataset_info['project'])
            
            # Пробуем разные версии если версия 1 не найдена
            versions_to_try = [dataset_info['version'], 2, 3, "latest"]
            dataset_downloaded = False
            
            for version in versions_to_try:
                try:
                    print(f"   🔄 Пробуем версию {version}...")
                    
                    # Создаем папку для датасета
                    dataset_path = Path(base_location) / dataset_info['name']
                    dataset_path.mkdir(parents=True, exist_ok=True)
                    
                    # Скачиваем датасет в формате COCO
                    dataset = project.version(version).download("coco", location=str(dataset_path))
                    
                    print(f"   ✅ Загружен с версией {version}")
                    print(f"   📁 Путь: {dataset.location}")
                    
                    # Показываем статистику
                    dataset_location = Path(dataset.location)
                    if dataset_location.exists():
                        train_images = len(list((dataset_location / "train").glob("*.jpg"))) if (dataset_location / "train").exists() else 0
                        valid_images = len(list((dataset_location / "valid").glob("*.jpg"))) if (dataset_location / "valid").exists() else 0
                        test_images = len(list((dataset_location / "test").glob("*.jpg"))) if (dataset_location / "test").exists() else 0
                        
                        print(f"   📊 Статистика:")
                        print(f"      Train: {train_images} изображений")
                        print(f"      Valid: {valid_images} изображений") 
                        print(f"      Test: {test_images} изображений")
                        print(f"      Всего: {train_images + valid_images + test_images} изображений")
                    
                    downloaded_datasets.append({
                        'name': dataset_info['name'],
                        'path': dataset.location,
                        'version': version,
                        'train_images': train_images,
                        'valid_images': valid_images,
                        'test_images': test_images
                    })
                    
                    dataset_downloaded = True
                    break
                    
                except Exception as e:
                    print(f"   ⚠️ Версия {version} не найдена: {str(e)[:100]}")
                    continue
            
            if not dataset_downloaded:
                print(f"   ❌ Не удалось загрузить датасет {dataset_info['name']}")
        
        except Exception as e:
            print(f"   ❌ Ошибка загрузки {dataset_info['name']}: {e}")
    
    # Итоговая статистика
    print(f"\n🎉 Загрузка завершена!")
    print(f"📊 Итоговая статистика:")
    
    total_train = sum(d['train_images'] for d in downloaded_datasets)
    total_valid = sum(d['valid_images'] for d in downloaded_datasets)
    total_test = sum(d['test_images'] for d in downloaded_datasets)
    total_images = total_train + total_valid + total_test
    
    print(f"   ✅ Загружено датасетов: {len(downloaded_datasets)}")
    print(f"   📸 Всего изображений: {total_images}")
    print(f"   📂 Train: {total_train}")
    print(f"   📂 Valid: {total_valid}")
    print(f"   📂 Test: {total_test}")
    
    print(f"\n📁 Загруженные датасеты:")
    for dataset in downloaded_datasets:
        print(f"   • {dataset['name']}: {dataset['path']}")
    
    return downloaded_datasets

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Загрузка открытых датасетов из RoboFlow Universe")
    parser.add_argument("--api-key", required=True, help="API ключ RoboFlow")
    parser.add_argument("--location", default="./dataset", help="Папка для сохранения датасетов")
    
    args = parser.parse_args()
    
    try:
        datasets = download_universe_datasets(args.api_key, args.location)
        print("\n🎯 Следующий шаг: запустите обучение модели")
        print(f"   python scripts/train_car_classifier.py --data-path {args.location}")
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        print("\n💡 Проверьте:")
        print("  - Правильность API ключа")
        print("  - Подключение к интернету")
