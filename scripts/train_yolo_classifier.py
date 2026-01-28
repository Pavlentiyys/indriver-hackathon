"""
Обучение модели классификации автомобилей на загруженных YOLO датасетах
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
import yaml
import os
from pathlib import Path
import argparse
from tqdm import tqdm
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

class CarConditionDataset(Dataset):
    """
    Датасет для загрузки изображений автомобилей из YOLO формата
    """
    def __init__(self, data_df, transform=None):
        self.data = data_df
        self.transform = transform
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data.iloc[idx]
        
        # Загружаем изображение
        try:
            image = Image.open(item['image_path']).convert('RGB')
        except Exception as e:
            print(f"Ошибка загрузки изображения {item['image_path']}: {e}")
            # Создаем пустое изображение в случае ошибки
            image = Image.new('RGB', (224, 224), color='gray')
        
        if self.transform:
            image = self.transform(image)
        
        # Подготавливаем метки
        cleanliness_label = item['cleanliness_label']  # 0=dirty, 1=clean
        damage_label = item['damage_label']            # 0=damaged, 1=intact
        
        return image, cleanliness_label, damage_label

class CarConditionClassifier(nn.Module):
    """
    Нейросеть для классификации состояния автомобиля
    """
    def __init__(self, num_classes_cleanliness=2, num_classes_damage=2):
        super(CarConditionClassifier, self).__init__()
        
        # Используем предобученную ResNet50
        self.backbone = models.resnet50(pretrained=True)
        
        # Замораживаем часть слоев для transfer learning
        for param in list(self.backbone.parameters())[:-20]:
            param.requires_grad = False
        
        # Убираем последний слой
        self.backbone.fc = nn.Identity()
        
        # Добавляем наши классификаторы
        self.cleanliness_classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes_cleanliness)
        )
        
        self.damage_classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes_damage)
        )
    
    def forward(self, x):
        # Извлекаем признаки
        features = self.backbone(x)
        
        # Получаем предсказания
        cleanliness_pred = self.cleanliness_classifier(features)
        damage_pred = self.damage_classifier(features)
        
        return cleanliness_pred, damage_pred

def parse_yolo_datasets(dataset_path):
    """
    Парсит YOLO датасеты и создает единый DataFrame для обучения
    """
    dataset_path = Path(dataset_path)
    
    all_data = []
    
    # Обрабатываем каждый датасет
    for dataset_name in [
        "car-scratch",
        "car-scratch-and-dent", 
        "rust-and-scrach"
    ]:
        dataset_dir = dataset_path / dataset_name
        
        if not dataset_dir.exists():
            print(f"⚠️ Датасет {dataset_name} не найден в {dataset_dir}")
            continue
            
        print(f"📂 Обрабатываем датасет: {dataset_name}")
        
        # Читаем конфигурацию
        config_file = dataset_dir / "data.yaml"
        if config_file.exists():
            with open(config_file, 'r') as f:
                config = yaml.safe_load(f)
            
            class_names = config.get('names', [])
            print(f"   Классы: {class_names}")
        else:
            print(f"   ⚠️ Файл data.yaml не найден")
            continue
        
        # Обрабатываем каждый split
        for split in ['train', 'valid', 'test']:
            split_dir = dataset_dir / split
            if not split_dir.exists():
                continue
                
            images_dir = split_dir / 'images'
            labels_dir = split_dir / 'labels'
            
            if not images_dir.exists():
                continue
                
            # Получаем все изображения
            image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
            print(f"   {split}: {len(image_files)} изображений")
            
            for image_file in image_files:
                # Определяем метки на основе имени датасета и содержимого
                cleanliness_label, damage_label = classify_image_from_dataset(
                    dataset_name, class_names, image_file, labels_dir
                )
                
                all_data.append({
                    'image_path': str(image_file),
                    'dataset': dataset_name,
                    'split': split,
                    'cleanliness_label': cleanliness_label,  # 0=dirty, 1=clean
                    'damage_label': damage_label,            # 0=damaged, 1=intact
                    'original_classes': str(class_names)
                })
    
    df = pd.DataFrame(all_data)
    
    print(f"\n📊 Общая статистика:")
    print(f"   Всего изображений: {len(df)}")
    print(f"   Чистота - Dirty: {len(df[df['cleanliness_label'] == 0])}, Clean: {len(df[df['cleanliness_label'] == 1])}")
    print(f"   Повреждения - Damaged: {len(df[df['damage_label'] == 0])}, Intact: {len(df[df['damage_label'] == 1])}")
    
    return df

def classify_image_from_dataset(dataset_name, class_names, image_file, labels_dir):
    """
    Определяет метки чистоты и повреждений на основе датасета и аннотаций
    """
    # Значения по умолчанию
    cleanliness_label = 1  # clean
    damage_label = 1       # intact
    
    # Анализируем классы в аннотациях YOLO
    label_file = labels_dir / (image_file.stem + '.txt')
    detected_classes = set()
    
    if label_file.exists():
        try:
            with open(label_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        class_id = int(parts[0])
                        if class_id < len(class_names):
                            detected_classes.add(class_names[class_id].lower())
        except Exception as e:
            print(f"   ⚠️ Ошибка чтения {label_file}: {e}")
    
    # Логика классификации на основе имени датасета и обнаруженных классов
    if dataset_name == "car-scratch":
        # Классы: ['0', 'Scratch', 'car-scratch']
        if any(cls in detected_classes for cls in ['scratch', 'car-scratch']):
            damage_label = 0  # damaged
        # Предполагаем, что машины относительно чистые если нет грязи
        
    elif dataset_name == "car-scratch-and-dent":
        # Классы: ['dent', 'dirt', 'scratch']
        if 'dirt' in detected_classes:
            cleanliness_label = 0  # dirty
        if any(cls in detected_classes for cls in ['dent', 'scratch']):
            damage_label = 0  # damaged
            
    elif dataset_name == "rust-and-scrach":
        # Классы: ['car', 'dunt', 'rust', 'scracth']
        if any(cls in detected_classes for cls in ['rust']):
            cleanliness_label = 0  # dirty (ржавчина = грязь)
        if any(cls in detected_classes for cls in ['dunt', 'rust', 'scracth']):
            damage_label = 0  # damaged
    
    return cleanliness_label, damage_label

def train_model(data_path, output_dir, epochs=30, batch_size=16, learning_rate=0.001):
    """
    Обучает модель классификации на YOLO датасетах
    """
    print("🚀 Начинаем обучение модели на YOLO датасетах...")
    
    # Создаем папку для результатов
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Подготавливаем данные
    print("📊 Парсим YOLO датасеты...")
    
    # Определяем какие датасеты использовать
    dataset_names = [
        "car-scratch",
        "car-scratch-and-dent", 
        "rust-and-scrach"
    ]
    
    df = parse_yolo_datasets(data_path)
    
    if len(df) == 0:
        print("❌ Не найдено данных для обучения!")
        return None
    
    # Разделяем на train/val/test на основе оригинального split
    train_df = df[df['split'] == 'train'].reset_index(drop=True)
    val_df = df[df['split'] == 'valid'].reset_index(drop=True)  
    test_df = df[df['split'] == 'test'].reset_index(drop=True)
    
    # Если один из splits пустой, перераспределяем
    if len(val_df) == 0:
        print("⚠️ Validation set пустой, создаем из train...")
        train_df, val_df = train_test_split(train_df, test_size=0.2, random_state=42)
    
    if len(test_df) == 0:
        print("⚠️ Test set пустой, создаем из train...")
        train_df, test_df = train_test_split(train_df, test_size=0.1, random_state=42)
    
    print(f"📊 Итоговое разделение:")
    print(f"   Train: {len(train_df)} изображений")
    print(f"   Validation: {len(val_df)} изображений")
    print(f"   Test: {len(test_df)} изображений")
    
    # Трансформации для изображений
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Создаем датасеты
    train_dataset = CarConditionDataset(train_df, transform=train_transform)
    val_dataset = CarConditionDataset(val_df, transform=val_transform)
    test_dataset = CarConditionDataset(test_df, transform=val_transform)
    
    # Создаем загрузчики данных
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    # Создаем модель
    print("🧠 Создаем модель...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используем устройство: {device}")
    
    model = CarConditionClassifier()
    model.to(device)
    
    # Настраиваем обучение
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)
    
    # Для отслеживания метрик
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    print("🔥 Начинаем обучение...")
    
    for epoch in range(epochs):
        # Обучение
        model.train()
        train_loss = 0.0
        train_progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        
        for images, cleanliness_labels, damage_labels in train_progress:
            images = images.to(device)
            cleanliness_labels = cleanliness_labels.to(device)
            damage_labels = damage_labels.to(device)
            
            optimizer.zero_grad()
            
            cleanliness_pred, damage_pred = model(images)
            
            loss1 = criterion(cleanliness_pred, cleanliness_labels)
            loss2 = criterion(damage_pred, damage_labels)
            loss = loss1 + loss2
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_progress.set_postfix({'loss': loss.item()})
        
        # Валидация
        model.eval()
        val_loss = 0.0
        val_progress = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]")
        
        with torch.no_grad():
            for images, cleanliness_labels, damage_labels in val_progress:
                images = images.to(device)
                cleanliness_labels = cleanliness_labels.to(device)
                damage_labels = damage_labels.to(device)
                
                cleanliness_pred, damage_pred = model(images)
                
                loss1 = criterion(cleanliness_pred, cleanliness_labels)
                loss2 = criterion(damage_pred, damage_labels)
                loss = loss1 + loss2
                
                val_loss += loss.item()
                val_progress.set_postfix({'loss': loss.item()})
        
        # Средние потери
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        
        print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}, Val Loss = {avg_val_loss:.4f}")
        
        # Сохраняем лучшую модель
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), output_dir / 'best_model.pth')
            print(f"💾 Сохранена лучшая модель с validation loss: {best_val_loss:.4f}")
        
        scheduler.step()
    
    # Сохраняем информацию о данных
    data_info = {
        'datasets_used': dataset_names,
        'total_images': len(df),
        'train_images': len(train_df),
        'val_images': len(val_df),
        'test_images': len(test_df),
        'cleanliness_distribution': {
            'dirty': int(len(df[df['cleanliness_label'] == 0])),
            'clean': int(len(df[df['cleanliness_label'] == 1]))
        },
        'damage_distribution': {
            'damaged': int(len(df[df['damage_label'] == 0])),
            'intact': int(len(df[df['damage_label'] == 1]))
        }
    }
    
    import json
    with open(output_dir / 'training_data_info.json', 'w') as f:
        json.dump(data_info, f, indent=2)
    
    # Строим графики обучения
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training Progress')
    plt.savefig(output_dir / 'training_progress.png')
    
    print(f"✅ Обучение завершено! Модель сохранена в {output_dir}")
    return model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обучение классификатора на YOLO датасетах")
    parser.add_argument("--data-path", default="./dataset", help="Путь к папке с датасетами")
    parser.add_argument("--output-dir", default="./trained_models", help="Папка для сохранения модели")
    parser.add_argument("--epochs", type=int, default=30, help="Количество эпох")
    parser.add_argument("--batch-size", type=int, default=16, help="Размер батча")
    parser.add_argument("--lr", type=float, default=0.001, help="Скорость обучения")
    
    args = parser.parse_args()
    
    # Импортируем train_test_split здесь, чтобы избежать ошибок
    from sklearn.model_selection import train_test_split
    
    train_model(
        data_path=args.data_path,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr
    )
