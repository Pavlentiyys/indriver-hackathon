"""
Альтернативный скрипт загрузки датасетов с детальным логированием
"""
import os
from roboflow import Roboflow
from pathlib import Path
import argparse
import shutil

def download_dataset_with_debug(api_key, workspace, project, version, location, format="coco"):
    """
    Загружает датасет с детальным логированием
    """
    print(f"🔄 Загружаем: {workspace}/{project} версия {version}")
    print(f"📁 В папку: {location}")
    print(f"📦 Формат: {format}")
    
    try:
        # Инициализируем RoboFlow
        rf = Roboflow(api_key=api_key)
        
        # Получаем проект
        workspace_obj = rf.workspace(workspace)
        project_obj = workspace_obj.project(project)
        
        # Получаем версию
        version_obj = project_obj.version(version)
        
        # Загружаем в указанном формате
        dataset = version_obj.download(format, location=location)
        
        print(f"✅ Загрузка завершена")
        print(f"📁 Реальный путь: {dataset.location}")
        
        # Проверяем содержимое
        dataset_path = Path(dataset.location)
        print(f"📂 Содержимое {dataset_path}:")
        
        for item in dataset_path.rglob("*"):
            if item.is_file():
                relative_path = item.relative_to(dataset_path)
                size = item.stat().st_size
                print(f"   📄 {relative_path} ({size} bytes)")
            elif item.is_dir() and item != dataset_path:
                relative_path = item.relative_to(dataset_path)
                files_count = len([f for f in item.iterdir() if f.is_file()])
                print(f"   📁 {relative_path}/ ({files_count} файлов)")
        
        return dataset.location
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Загрузка датасета с отладкой")
    parser.add_argument("--api-key", required=True, help="API ключ RoboFlow")
    parser.add_argument("--workspace", required=True, help="Workspace")
    parser.add_argument("--project", required=True, help="Project ID")
    parser.add_argument("--version", type=int, default=1, help="Версия")
    parser.add_argument("--location", required=True, help="Папка для сохранения")
    parser.add_argument("--format", default="coco", help="Формат датасета (coco, yolov8, etc)")
    
    args = parser.parse_args()
    
    # Создаем папку если не существует
    Path(args.location).mkdir(parents=True, exist_ok=True)
    
    result = download_dataset_with_debug(
        api_key=args.api_key,
        workspace=args.workspace,
        project=args.project,
        version=args.version,
        location=args.location,
        format=args.format
    )
    
    if result:
        print(f"\n✅ Успешно загружено в: {result}")
    else:
        print(f"\n❌ Загрузка не удалась")

if __name__ == "__main__":
    main()
