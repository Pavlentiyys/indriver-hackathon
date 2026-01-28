"""
Простой скрипт для создания версий датасетов через веб API RoboFlow
"""
import argparse
import requests
import json

def create_version(api_key, workspace, project_id):
    """
    Создает версию проекта через API
    """
    print(f"🔧 Создаем версию для {project_id}...")
    
    url = f"https://api.roboflow.com/{workspace}/{project_id}/versions"
    
    headers = {
        'Authorization': f'Bearer {api_key}',
        'Content-Type': 'application/json'
    }
    
    # Базовые настройки версии
    data = {
        "settings": {
            "preprocessing": {
                "auto-orient": {"enabled": True},
                "resize": {
                    "enabled": True,
                    "format": "Stretch to",
                    "width": 640,
                    "height": 640
                }
            },
            "augmentation": {}
        }
    }
    
    try:
        response = requests.post(url, headers=headers, json=data)
        
        if response.status_code in [200, 201]:
            result = response.json()
            print(f"   ✅ Версия создана: {result}")
            return True
        else:
            print(f"   ❌ Ошибка {response.status_code}: {response.text}")
            return False
            
    except Exception as e:
        print(f"   ❌ Ошибка API: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Создание версий для проектов RoboFlow")
    parser.add_argument("--api-key", required=True, help="API ключ RoboFlow")
    parser.add_argument("--workspace", default="pashaprivet", help="Workspace")
    
    args = parser.parse_args()
    
    # Ваши проекты
    projects = [
        "rust-n-scrach-km7qc",
        "scrach-n-dent-gfa8n", 
        "scratch-zjnrr"
    ]
    
    print(f"🚀 Создаем версии для {len(projects)} проектов...")
    
    for project_id in projects:
        create_version(args.api_key, args.workspace, project_id)
    
    print(f"\n✅ Готово! Теперь можно загружать датасеты.")

if __name__ == "__main__":
    main()
