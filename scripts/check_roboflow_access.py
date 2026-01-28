"""
Скрипт для проверки доступных workspace и проектов в RoboFlow
"""
import argparse
from roboflow import Roboflow

def list_workspaces_and_projects(api_key):
    """
    Показывает доступные workspace и проекты
    """
    print(f"🔍 Проверяем доступные ресурсы с API ключом...")
    
    try:
        # Инициализируем RoboFlow
        rf = Roboflow(api_key=api_key)
        
        # Получаем информацию о workspace
        print(f"📋 Доступные workspace:")
        
        # Пытаемся получить workspace по умолчанию
        try:
            workspace = rf.workspace()  # Без параметров берет дефолтный
            print(f"  ✅ Основной workspace: {workspace.id}")
            
            # Получаем проекты в этом workspace
            projects = workspace.list_projects()
            print(f"  📁 Проекты в workspace '{workspace.id}':")
            
            for project in projects:
                print(f"    - {project.id} ({project.name})")
                
                # Пытаемся получить версии проекта
                try:
                    project_obj = workspace.project(project.id)
                    versions = project_obj.list_versions()
                    print(f"      Версии: {[v.id for v in versions]}")
                except Exception as e:
                    print(f"      Не удалось получить версии: {e}")
            
        except Exception as e:
            print(f"  ❌ Ошибка получения workspace: {e}")
            
        # Альтернативный способ - попробовать разные варианты
        print(f"\n🔍 Пробуем альтернативные названия workspace:")
        
        possible_workspaces = [
            "pashaprivet",
            "pashaprivet-g3jyx",  # иногда добавляется суффикс
            rf.api_key[:10],      # иногда workspace = начало API ключа
        ]
        
        for ws_name in possible_workspaces:
            try:
                workspace = rf.workspace(ws_name)
                print(f"  ✅ Найден workspace: {ws_name}")
                
                projects = workspace.list_projects()
                print(f"    📁 Проекты:")
                for project in projects:
                    print(f"      - {project.id}")
                    
            except Exception as e:
                print(f"  ❌ Workspace '{ws_name}' недоступен: {str(e)[:100]}...")
        
    except Exception as e:
        print(f"❌ Общая ошибка: {e}")
        print("\n💡 Проверьте:")
        print("  - Правильность API ключа")
        print("  - Подключение к интернету")
        print("  - Права доступа к проектам")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Проверка доступных ресурсов RoboFlow")
    parser.add_argument("--api-key", required=True, help="API ключ RoboFlow")
    
    args = parser.parse_args()
    
    list_workspaces_and_projects(args.api_key)
