"""
Скрипт для загрузки ваших конкретных датасетов с RoboFlow
"""
import os
from roboflow import Roboflow
from pathlib import Path
import argparse

def download_all_datasets(api_key):
    """
    Загружает все три ваших датасета
    """
    print(f"🔄 Подключаемся к RoboFlow...")
    
    # Инициализируем RoboFlow
    rf = Roboflow(api_key=api_key)
    workspace = rf.workspace("pashaprivet")
    
    # Список ваших проектов
    projects = [
        {
            "id": "rust-n-scrach-km7qc",
            "name": "rust-n-scrach",
            "location": "./dataset/rust-n-scrach",
            "type": "instance-segmentation"
        },
        {
            "id": "scrach-n-dent-gfa8n", 
            "name": "scrach-n-dent",
            "location": "./dataset/scrach-n-dent",
            "type": "object-detection"
        },
        {
            "id": "scratch-zjnrr",
            "name": "scratch", 
            "location": "./dataset/scratch",
            "type": "object-detection"
        }
    ]
    
    for project_info in projects:
        try:
            print(f"\n📂 Загружаем проект: {project_info['name']}")
            print(f"   ID: {project_info['id']}")
            print(f"   Тип: {project_info['type']}")
            
            # Получаем проект
            project = workspace.project(project_info["id"])
            
            # Пытаемся создать версию, если её нет
            try:
                print(f"🔧 Создаём версию датасета...")
                version = project.generate_version()
                print(f"✅ Создана версия: {version.id}")
            except Exception as e:
                print(f"⚠️ Не удалось создать версию (возможно уже есть): {e}")
                # Пытаемся получить существующие версии
                versions = project.list_versions()
                if versions:
                    version = versions[0]  # Берём первую доступную
                    print(f"✅ Используем существующую версию: {version.id}")
                else:
                    print(f"❌ Нет доступных версий для {project_info['name']}")
                    continue
            
            # Загружаем датасет
            print(f"⬇️ Загружаем датасет...")
            
            # Для instance segmentation используем COCO, для object detection - YOLO
            format_type = "coco" if project_info['type'] == 'instance-segmentation' else "yolov8"
            
            dataset = version.download(format_type, location=project_info["location"])
            
            print(f"✅ Датасет '{project_info['name']}' загружен в: {dataset.location}")
            
            # Показываем содержимое
            dataset_path = Path(dataset.location)
            print(f"📁 Содержимое:")
            for item in dataset_path.iterdir():
                if item.is_dir():
                    file_count = len(list(item.glob("*")))
                    print(f"  📂 {item.name}/ ({file_count} файлов)")
                else:
                    print(f"  📄 {item.name}")
            
        except Exception as e:
            print(f"❌ Ошибка при загрузке {project_info['name']}: {e}")
            continue
    
    print(f"\n🎉 Загрузка завершена!")
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Загрузка всех ваших датасетов с RoboFlow")
    parser.add_argument("--api-key", required=True, help="API ключ RoboFlow")
    
    args = parser.parse_args()
    
    try:
        download_all_datasets(args.api_key)
    except Exception as e:
        print(f"❌ Критическая ошибка: {e}")
        print("\n💡 Проверьте:")
        print("  - Правильность API ключа")
        print("  - Доступность интернета")
        print("  - Права доступа к проектам")
