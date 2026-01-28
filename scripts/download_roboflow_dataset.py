"""
Скрипт для загрузки датасета с RoboFlow
"""
import os
from roboflow import Roboflow
from pathlib import Path
import argparse

def download_dataset(api_key, workspace, project, version=1, format="coco", location="./dataset"):
    """
    Загружает датасет с RoboFlow
    
    Args:
        api_key: API ключ от RoboFlow
        workspace: название workspace в RoboFlow
        project: название проекта
        version: версия датасета (по умолчанию 1)
        format: формат данных (coco, yolo, etc.)
        location: куда сохранить датасет
    """
    print(f"🔄 Подключаемся к RoboFlow...")
    
    # Инициализируем RoboFlow
    rf = Roboflow(api_key=api_key)
    
    # Получаем проект
    project_obj = rf.workspace(workspace).project(project)
    
    # Скачиваем датасет
    dataset = project_obj.version(version).download(format, location=location)
    
    print(f"✅ Датасет загружен в: {dataset.location}")
    
    # Показываем структуру датасета
    dataset_path = Path(dataset.location)
    print(f"\n📁 Структура датасета:")
    file_count = 0
    for item in dataset_path.rglob("*"):
        if item.is_file():
            print(f"  {item.relative_to(dataset_path)}")
            file_count += 1
            if file_count > 20:  # Ограничиваем вывод
                print(f"  ... и еще {len(list(dataset_path.rglob('*'))) - file_count} файлов")
                break
    
    return dataset.location

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Загрузка датасета с RoboFlow")
    parser.add_argument("--api-key", required=True, help="API ключ RoboFlow")
    parser.add_argument("--workspace", required=True, help="Workspace в RoboFlow")
    parser.add_argument("--project", required=True, help="Название проекта")
    parser.add_argument("--version", type=int, default=1, help="Версия датасета")
    parser.add_argument("--format", default="coco", help="Формат датасета")
    parser.add_argument("--location", default="./dataset", help="Папка для сохранения")
    
    args = parser.parse_args()
    
    try:
        download_dataset(
            api_key=args.api_key,
            workspace=args.workspace,
            project=args.project,
            version=args.version,
            format=args.format,
            location=args.location
        )
        print("\n🎉 Загрузка завершена успешно!")
    except Exception as e:
        print(f"❌ Ошибка при загрузке датасета: {e}")
        print("\n💡 Проверьте:")
        print("  - Правильность API ключа")
        print("  - Название workspace и проекта")
        print("  - Доступность интернета")
