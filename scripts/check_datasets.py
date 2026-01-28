"""
Скрипт для детальной проверки загруженных датасетов
"""
import os
from pathlib import Path

def check_datasets(base_path="./dataset"):
    """
    Проверяет содержимое загруженных датасетов
    """
    base_path = Path(base_path)
    
    print(f"🔍 Проверяем датасеты в: {base_path.absolute()}")
    
    if not base_path.exists():
        print(f"❌ Папка {base_path} не существует")
        return
    
    dataset_dirs = [d for d in base_path.iterdir() if d.is_dir()]
    
    if not dataset_dirs:
        print(f"❌ Нет папок с датасетами в {base_path}")
        return
    
    print(f"📂 Найдено папок: {len(dataset_dirs)}")
    
    for dataset_dir in dataset_dirs:
        print(f"\n📁 Датасет: {dataset_dir.name}")
        print(f"   Путь: {dataset_dir.absolute()}")
        
        # Проверяем содержимое
        all_files = list(dataset_dir.rglob("*"))
        files = [f for f in all_files if f.is_file()]
        dirs = [d for d in all_files if d.is_dir()]
        
        print(f"   📄 Всего файлов: {len(files)}")
        print(f"   📁 Всего папок: {len(dirs)}")
        
        if files:
            print(f"   📋 Файлы:")
            for file in files[:10]:  # Показываем первые 10 файлов
                relative_path = file.relative_to(dataset_dir)
                file_size = file.stat().st_size if file.exists() else 0
                print(f"      {relative_path} ({file_size} bytes)")
            
            if len(files) > 10:
                print(f"      ... и еще {len(files) - 10} файлов")
        
        if dirs:
            print(f"   📂 Подпапки:")
            for dir in dirs:
                relative_path = dir.relative_to(dataset_dir)
                files_in_dir = len([f for f in dir.rglob("*") if f.is_file()])
                print(f"      {relative_path}/ ({files_in_dir} файлов)")
        
        # Ищем изображения
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        images = []
        for ext in image_extensions:
            images.extend(dataset_dir.rglob(f"*{ext}"))
            images.extend(dataset_dir.rglob(f"*{ext.upper()}"))
        
        print(f"   🖼️ Изображений: {len(images)}")
        
        # Ищем аннотации
        annotation_files = list(dataset_dir.rglob("*annotations*.json")) + list(dataset_dir.rglob("*.json"))
        print(f"   📝 JSON файлов: {len(annotation_files)}")
        
        for ann_file in annotation_files:
            relative_path = ann_file.relative_to(dataset_dir)
            print(f"      {relative_path}")

if __name__ == "__main__":
    check_datasets("./dataset")
