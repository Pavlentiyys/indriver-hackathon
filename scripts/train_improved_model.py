"""
Улучшенный скрипт обучения с борьбой против переобучения
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms, models
from PIL import Image
import json
import os
from pathlib import Path
import argparse
from tqdm import tqdm
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter
import random

# Для воспроизводимости результатов
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

class ImprovedCarConditionDataset(Dataset):
    """
    Улучшенный датасет с лучшей аугментацией
    """
    def __init__(self, data, transform=None, is_training=True):
        self.data = data
        self.transform = transform
        self.is_training = is_training
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data.iloc[idx]
        
        try:
            image = Image.open(item['image_path']).convert('RGB')
        except Exception as e:
            print(f"Ошибка загрузки {item['image_path']}: {e}")
            image = Image.new('RGB', (224, 224), color='gray')
        
        if self.transform:
            image = self.transform(image)
        
        # Улучшенное определение классов
        cleanliness_label = 1 if item['cleanliness'] == 'clean' else 0
        damage_label = 1 if item['damage'] == 'intact' else 0
        
        return image, cleanliness_label, damage_label

class ImprovedCarConditionClassifier(nn.Module):
    """
    Улучшенная модель с лучшей регуляризацией
    """
    def __init__(self, num_classes_cleanliness=2, num_classes_damage=2, dropout_rate=0.6):
        super(ImprovedCarConditionClassifier, self).__init__()
        
        # Используем EfficientNet вместо ResNet для лучшего качества
        try:
            from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
            self.backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            backbone_features = 1280
        except:
            # Fallback к ResNet если EfficientNet недоступен
            self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            backbone_features = 2048
            self.backbone.fc = nn.Identity()
        
        # Заморозим больше слоев в начале
        total_params = len(list(self.backbone.parameters()))
        freeze_until = int(total_params * 0.7)  # Заморозим 70% слоев
        
        for i, param in enumerate(self.backbone.parameters()):
            if i < freeze_until:
                param.requires_grad = False
        
        # Более сложные классификаторы с batch normalization
        self.cleanliness_classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.BatchNorm1d(backbone_features),
            nn.Dropout(dropout_rate),
            nn.Linear(backbone_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout_rate * 0.7),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(128, num_classes_cleanliness)
        )
        
        self.damage_classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.BatchNorm1d(backbone_features),
            nn.Dropout(dropout_rate),
            nn.Linear(backbone_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout_rate * 0.7),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(128, num_classes_damage)
        )
    
    def forward(self, x):
        try:
            # Для EfficientNet
            features = self.backbone.features(x)
        except:
            # Для ResNet
            features = self.backbone(x)
            if len(features.shape) == 4:  # Если не сплющен
                features = torch.mean(features, dim=[2, 3])  # Global average pooling
        
        cleanliness_pred = self.cleanliness_classifier(features if len(features.shape) == 4 else features.view(features.size(0), -1, 1, 1))
        damage_pred = self.damage_classifier(features if len(features.shape) == 4 else features.view(features.size(0), -1, 1, 1))
        
        return cleanliness_pred, damage_pred

def create_balanced_sampler(labels):
    """
    Создает balanced sampler для борьбы с несбалансированностью классов
    """
    class_counts = Counter(labels)
    class_weights = {cls: 1.0/count for cls, count in class_counts.items()}
    sample_weights = [class_weights[label] for label in labels]
    
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

def get_improved_transforms():
    """
    Улучшенные трансформации с более агрессивной аугментацией
    """
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.3,
            hue=0.1
        ),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1),
            scale=(0.9, 1.1)
        ),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        # Добавляем случайное стирание для регуляризации
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15))
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    return train_transform, val_transform

def improved_parse_yolo_datasets(base_path):
    """
    Улучшенный парсинг с лучшей классификацией
    """
    base_path = Path(base_path)
    all_data = []
    
    # Маппинг классов для определения состояния
    class_mappings = {
        'cleanliness': {
            'clean_indicators': ['clean', 'car', 'vehicle'],
            'dirty_indicators': ['dirt', 'dirty', 'mud', 'dust', 'stain']
        },
        'damage': {
            'intact_indicators': ['clean', 'car', 'vehicle', 'good'],  
            'damaged_indicators': ['scratch', 'dent', 'rust', 'damage', 'scracth', 'dunt']
        }
    }
    
    datasets = [
        {'name': 'car-scratch', 'classes': ['0', 'Scratch', 'car-scratch']},
        {'name': 'car-scratch-and-dent', 'classes': ['dent', 'dirt', 'scratch']},
        {'name': 'rust-and-scrach', 'classes': ['car', 'dunt', 'rust', 'scracth']}
    ]
    
    for dataset_info in datasets:
        dataset_path = base_path / dataset_info['name']
        if not dataset_path.exists():
            continue
            
        print(f"📂 Обрабатываем {dataset_info['name']}")
        classes = dataset_info['classes']
        
        for split in ['train', 'valid', 'test']:
            split_path = dataset_path / split
            if not split_path.exists():
                continue
                
            images_path = split_path / 'images'
            labels_path = split_path / 'labels'
            
            if not images_path.exists():
                continue
                
            for image_file in images_path.glob('*.jpg'):
                label_file = labels_path / f"{image_file.stem}.txt"
                
                # Определяем состояние на основе наличия объектов
                cleanliness = 'clean'
                damage = 'intact'
                
                if label_file.exists():
                    with open(label_file, 'r') as f:
                        lines = f.read().strip().split('\n')
                        
                    detected_classes = []
                    for line in lines:
                        if line.strip():
                            class_id = int(line.split()[0])
                            if class_id < len(classes):
                                detected_classes.append(classes[class_id].lower())
                    
                    # Улучшенная логика определения состояния
                    for cls in detected_classes:
                        # Проверяем грязь
                        if any(indicator in cls for indicator in class_mappings['cleanliness']['dirty_indicators']):
                            cleanliness = 'dirty'
                        
                        # Проверяем повреждения
                        if any(indicator in cls for indicator in class_mappings['damage']['damaged_indicators']):
                            damage = 'damaged'
                
                all_data.append({
                    'image_path': str(image_file),
                    'cleanliness': cleanliness,
                    'damage': damage,
                    'split': split,
                    'dataset': dataset_info['name']
                })
    
    df = pd.DataFrame(all_data)
    
    # Статистика
    print(f"\n📊 Общая статистика:")
    print(f"Всего изображений: {len(df)}")
    print(f"Чистота: {df['cleanliness'].value_counts().to_dict()}")
    print(f"Повреждения: {df['damage'].value_counts().to_dict()}")
    
    # Балансировка данных - дублируем редкие классы
    clean_count = len(df[df['cleanliness'] == 'clean'])
    dirty_count = len(df[df['cleanliness'] == 'dirty'])
    
    if dirty_count > 0 and clean_count / dirty_count > 3:
        print(f"🔄 Балансируем данные: clean={clean_count}, dirty={dirty_count}")
        dirty_samples = df[df['cleanliness'] == 'dirty']
        # Дублируем грязные образцы
        multiply_factor = min(5, clean_count // dirty_count)
        for _ in range(multiply_factor - 1):
            df = pd.concat([df, dirty_samples], ignore_index=True)
        print(f"После балансировки: {len(df)} изображений")
    
    return df

def train_improved_model(data_path, output_dir, epochs=40, batch_size=16, learning_rate=0.0001):
    """
    Улучшенное обучение с early stopping и лучшими параметрами
    """
    print("🚀 Начинаем улучшенное обучение модели...")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Подготавливаем данные
    df = improved_parse_yolo_datasets(data_path)
    
    # Разделяем данные
    train_df = df[df['split'] == 'train'].reset_index(drop=True)
    val_df = df[df['split'] == 'valid'].reset_index(drop=True)
    test_df = df[df['split'] == 'test'].reset_index(drop=True)
    
    if len(val_df) == 0:
        print("⚠️ Создаем валидационную выборку из тренировочной")
        train_df, val_df = train_test_split(train_df, test_size=0.2, random_state=42)
    
    print(f"📊 Разделение: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    
    # Улучшенные трансформации
    train_transform, val_transform = get_improved_transforms()
    
    # Создаем датасеты
    train_dataset = ImprovedCarConditionDataset(train_df, transform=train_transform, is_training=True)
    val_dataset = ImprovedCarConditionDataset(val_df, transform=val_transform, is_training=False)
    
    # Создаем balanced sampler для тренировочных данных
    train_cleanliness_labels = train_df['cleanliness'].map({'clean': 1, 'dirty': 0}).tolist()
    train_sampler = create_balanced_sampler(train_cleanliness_labels)
    
    # Создаем загрузчики данных
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        sampler=train_sampler,
        num_workers=2,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    # Создаем модель
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используем устройство: {device}")
    
    model = ImprovedCarConditionClassifier(dropout_rate=0.7)
    model.to(device)
    
    # Вычисляем веса классов для loss function
    clean_weight = len(train_df) / (2 * len(train_df[train_df['cleanliness'] == 'clean']))
    dirty_weight = len(train_df) / (2 * len(train_df[train_df['cleanliness'] == 'dirty']))
    cleanliness_weights = torch.tensor([dirty_weight, clean_weight]).to(device)
    
    intact_weight = len(train_df) / (2 * len(train_df[train_df['damage'] == 'intact']))
    damaged_weight = len(train_df) / (2 * len(train_df[train_df['damage'] == 'damaged']))
    damage_weights = torch.tensor([damaged_weight, intact_weight]).to(device)
    
    # Взвешенная функция потерь
    cleanliness_criterion = nn.CrossEntropyLoss(weight=cleanliness_weights)
    damage_criterion = nn.CrossEntropyLoss(weight=damage_weights)
    
    # Оптимизатор с weight decay для регуляризации
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    
    # Более агрессивный scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    
    # Early stopping
    best_val_loss = float('inf')
    patience = 8
    patience_counter = 0
    
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    
    print("🔥 Начинаем обучение...")
    
    for epoch in range(epochs):
        # Обучение
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        train_progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        
        for images, cleanliness_labels, damage_labels in train_progress:
            images = images.to(device, non_blocking=True)
            cleanliness_labels = cleanliness_labels.to(device, non_blocking=True)
            damage_labels = damage_labels.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            
            cleanliness_pred, damage_pred = model(images)
            
            loss1 = cleanliness_criterion(cleanliness_pred, cleanliness_labels)
            loss2 = damage_criterion(damage_pred, damage_labels)
            loss = loss1 + loss2
            
            loss.backward()
            
            # Градиентный клиппинг
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            
            clean_correct = (torch.argmax(cleanliness_pred, dim=1) == cleanliness_labels).sum().item()
            damage_correct = (torch.argmax(damage_pred, dim=1) == damage_labels).sum().item()
            train_correct += clean_correct + damage_correct
            train_total += 2 * images.size(0)
            
            train_progress.set_postfix({
                'loss': loss.item(),
                'acc': f"{100 * train_correct / train_total:.1f}%"
            })
        
        # Валидация
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, cleanliness_labels, damage_labels in val_loader:
                images = images.to(device, non_blocking=True)
                cleanliness_labels = cleanliness_labels.to(device, non_blocking=True)
                damage_labels = damage_labels.to(device, non_blocking=True)
                
                cleanliness_pred, damage_pred = model(images)
                
                loss1 = cleanliness_criterion(cleanliness_pred, cleanliness_labels)
                loss2 = damage_criterion(damage_pred, damage_labels)
                loss = loss1 + loss2
                
                val_loss += loss.item()
                
                clean_correct = (torch.argmax(cleanliness_pred, dim=1) == cleanliness_labels).sum().item()
                damage_correct = (torch.argmax(damage_pred, dim=1) == damage_labels).sum().item()
                val_correct += clean_correct + damage_correct
                val_total += 2 * images.size(0)
        
        # Метрики
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        avg_train_acc = train_correct / train_total
        avg_val_acc = val_correct / val_total
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_accuracies.append(avg_train_acc)
        val_accuracies.append(avg_val_acc)
        
        print(f"Epoch {epoch+1}/{epochs}:")
        print(f"  Train Loss: {avg_train_loss:.4f}, Train Acc: {avg_train_acc:.4f}")
        print(f"  Val Loss: {avg_val_loss:.4f}, Val Acc: {avg_val_acc:.4f}")
        print(f"  LR: {scheduler.get_last_lr()[0]:.6f}")
        
        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), output_dir / 'best_model.pth')
            print(f"💾 Сохранена лучшая модель с val_loss: {best_val_loss:.4f}")
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f"🛑 Early stopping на эпохе {epoch+1}")
            break
        
        scheduler.step()
    
    # Графики
    fig, ((ax1, ax2)) = plt.subplots(1, 2, figsize=(15, 5))
    
    ax1.plot(train_losses, label='Train Loss')
    ax1.plot(val_losses, label='Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.set_title('Training Progress - Loss')
    
    ax2.plot(train_accuracies, label='Train Accuracy')
    ax2.plot(val_accuracies, label='Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.set_title('Training Progress - Accuracy')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'improved_training_progress.png', dpi=300, bbox_inches='tight')
    
    # Сохраняем метрики
    metrics = {
        'best_val_loss': best_val_loss,
        'final_train_acc': avg_train_acc,
        'final_val_acc': avg_val_acc,
        'total_epochs': epoch + 1,
        'early_stopped': patience_counter >= patience
    }
    
    with open(output_dir / 'improved_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"✅ Улучшенное обучение завершено! Результаты в {output_dir}")
    return model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Улучшенное обучение классификатора")
    parser.add_argument("--data-path", required=True, help="Путь к датасету")
    parser.add_argument("--output-dir", default="./trained_models_improved", help="Папка для сохранения")
    parser.add_argument("--epochs", type=int, default=40, help="Количество эпох")
    parser.add_argument("--batch-size", type=int, default=16, help="Размер батча")
    parser.add_argument("--lr", type=float, default=0.0001, help="Скорость обучения")
    
    args = parser.parse_args()
    
    train_improved_model(
        data_path=args.data_path,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr
    )
