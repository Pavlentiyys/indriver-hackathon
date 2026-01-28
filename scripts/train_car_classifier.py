"""
Обучение нейросети для классификации состояния автомобилей
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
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
import matplotlib.pyplot as plt
import seaborn as sns

class CarConditionDataset(Dataset):
    """
    Датасет для загрузки изображений автомобилей
    """
    def __init__(self, data, transform=None):
        self.data = data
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
        cleanliness_label = 1 if item['cleanliness'] == 'clean' else 0
        damage_label = 1 if item['damage'] == 'intact' else 0
        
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

def prepare_roboflow_data(dataset_path):
    """
    Подготавливает данные из RoboFlow формата
    """
    dataset_path = Path(dataset_path)
    
    # Ищем аннотации
    annotations = []
    
    for split in ['train', 'valid', 'test']:
        split_path = dataset_path / split
        if split_path.exists():
            print(f"📂 Обрабатываем split: {split}")
            
            # Загружаем аннотации (для COCO формата)
            annotation_file = split_path / '_annotations.coco.json'
            if annotation_file.exists():
                with open(annotation_file, 'r', encoding='utf-8') as f:
                    coco_data = json.load(f)
                
                # Создаем маппинг категорий
                categories = {cat['id']: cat['name'] for cat in coco_data['categories']}
                print(f"  📋 Найденные категории: {list(categories.values())}")
                
                # Обрабатываем изображения
                for img in coco_data['images']:
                    image_path = split_path / img['file_name']
                    
                    if not image_path.exists():
                        print(f"  ⚠️ Файл не найден: {image_path}")
                        continue
                    
                    # Получаем аннотации для этого изображения
                    img_annotations = [ann for ann in coco_data['annotations'] if ann['image_id'] == img['id']]
                    
                    # Определяем классы (это нужно адаптировать под ваш датасет)
                    cleanliness = 'clean'  # по умолчанию
                    damage = 'intact'      # по умолчанию
                    
                    # Анализируем аннотации и определяем состояние
                    for ann in img_annotations:
                        category_name = categories[ann['category_id']].lower()
                        
                        # Адаптируйте эти условия под ваши классы в RoboFlow
                        if any(word in category_name for word in ['dirty', 'грязн', 'пыльн', 'загрязн']):
                            cleanliness = 'dirty'
                        if any(word in category_name for word in ['damage', 'поврежд', 'царапин', 'вмятин', 'ржавч']):
                            damage = 'damaged'
                    
                    annotations.append({
                        'image_path': str(image_path),
                        'cleanliness': cleanliness,
                        'damage': damage,
                        'split': split
                    })
            
            # Если нет COCO аннотаций, просто добавляем все изображения с дефолтными метками
            else:
                print(f"  ⚠️ Аннотации COCO не найдены в {split_path}")
                for img_file in split_path.glob("*.jpg"):
                    annotations.append({
                        'image_path': str(img_file),
                        'cleanliness': 'clean',  # дефолтные значения
                        'damage': 'intact',
                        'split': split
                    })
                for img_file in split_path.glob("*.png"):
                    annotations.append({
                        'image_path': str(img_file),
                        'cleanliness': 'clean',
                        'damage': 'intact',
                        'split': split
                    })
    
    if not annotations:
        raise ValueError("❌ Не найдено ни одного изображения в датасете!")
    
    return pd.DataFrame(annotations)

def evaluate_model(model, dataloader, device, criterion):
    """
    Оценивает модель на тестовых данных
    """
    model.eval()
    total_loss = 0.0
    cleanliness_preds = []
    cleanliness_labels = []
    damage_preds = []
    damage_labels = []
    
    with torch.no_grad():
        for images, clean_labels, damage_labels_batch in tqdm(dataloader, desc="Evaluation"):
            images = images.to(device)
            clean_labels = clean_labels.to(device)
            damage_labels_batch = damage_labels_batch.to(device)
            
            cleanliness_pred, damage_pred = model(images)
            
            loss1 = criterion(cleanliness_pred, clean_labels)
            loss2 = criterion(damage_pred, damage_labels_batch)
            loss = loss1 + loss2
            
            total_loss += loss.item()
            
            # Сохраняем предсказания для метрик
            cleanliness_preds.extend(torch.argmax(cleanliness_pred, dim=1).cpu().numpy())
            cleanliness_labels.extend(clean_labels.cpu().numpy())
            damage_preds.extend(torch.argmax(damage_pred, dim=1).cpu().numpy())
            damage_labels.extend(damage_labels_batch.cpu().numpy())
    
    return {
        'loss': total_loss / len(dataloader),
        'cleanliness_accuracy': sum(1 for p, l in zip(cleanliness_preds, cleanliness_labels) if p == l) / len(cleanliness_preds),
        'damage_accuracy': sum(1 for p, l in zip(damage_preds, damage_labels) if p == l) / len(damage_preds),
        'cleanliness_preds': cleanliness_preds,
        'cleanliness_labels': cleanliness_labels,
        'damage_preds': damage_preds,
        'damage_labels': damage_labels
    }

def train_model(data_path, output_dir, epochs=50, batch_size=32, learning_rate=0.001):
    """
    Обучает модель классификации
    """
    print("🚀 Начинаем обучение модели...")
    
    # Создаем папку для результатов
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Подготавливаем данные
    print("📊 Подготавливаем данные...")
    df = prepare_roboflow_data(data_path)
    
    print(f"📈 Статистика датасета:")
    print(f"  Всего изображений: {len(df)}")
    print(f"  Чистота - Clean: {len(df[df['cleanliness'] == 'clean'])}, Dirty: {len(df[df['cleanliness'] == 'dirty'])}")
    print(f"  Повреждения - Intact: {len(df[df['damage'] == 'intact'])}, Damaged: {len(df[df['damage'] == 'damaged'])}")
    
    # Разделяем на train/val/test
    train_df = df[df['split'] == 'train'].reset_index(drop=True)
    val_df = df[df['split'] == 'valid'].reset_index(drop=True)
    test_df = df[df['split'] == 'test'].reset_index(drop=True)
    
    # Если нет готового разделения, создаем его
    if len(train_df) == 0:
        print("⚠️ Не найдено готового разделения train/val/test. Создаем автоматически...")
        train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42)
        val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)
        train_df = train_df.reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)
    
    print(f"📊 Разделение данных:")
    print(f"  Train: {len(train_df)} изображений")
    print(f"  Validation: {len(val_df)} изображений") 
    print(f"  Test: {len(test_df)} изображений")
    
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
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    
    # Для отслеживания метрик
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    best_val_loss = float('inf')
    
    print("🔥 Начинаем обучение...")
    
    for epoch in range(epochs):
        # Обучение
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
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
            
            # Подсчет точности
            clean_correct = (torch.argmax(cleanliness_pred, dim=1) == cleanliness_labels).sum().item()
            damage_correct = (torch.argmax(damage_pred, dim=1) == damage_labels).sum().item()
            train_correct += clean_correct + damage_correct
            train_total += 2 * images.size(0)  # 2 задачи классификации
            
            train_progress.set_postfix({
                'loss': loss.item(), 
                'acc': f"{100 * train_correct / train_total:.1f}%"
            })
        
        # Валидация
        val_metrics = evaluate_model(model, val_loader, device, criterion)
        
        # Средние метрики
        avg_train_loss = train_loss / len(train_loader)
        avg_train_acc = train_correct / train_total
        avg_val_acc = (val_metrics['cleanliness_accuracy'] + val_metrics['damage_accuracy']) / 2
        
        train_losses.append(avg_train_loss)
        val_losses.append(val_metrics['loss'])
        train_accuracies.append(avg_train_acc)
        val_accuracies.append(avg_val_acc)
        
        print(f"Epoch {epoch+1}/{epochs}:")
        print(f"  Train Loss: {avg_train_loss:.4f}, Train Acc: {avg_train_acc:.4f}")
        print(f"  Val Loss: {val_metrics['loss']:.4f}, Val Acc: {avg_val_acc:.4f}")
        print(f"  Cleanliness Acc: {val_metrics['cleanliness_accuracy']:.4f}")
        print(f"  Damage Acc: {val_metrics['damage_accuracy']:.4f}")
        
        # Сохраняем лучшую модель
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            torch.save(model.state_dict(), output_dir / 'best_model.pth')
            print(f"💾 Сохранена лучшая модель с validation loss: {best_val_loss:.4f}")
        
        scheduler.step()
    
    # Тестирование на тестовом наборе
    print("\n🧪 Тестирование на тестовом наборе...")
    test_metrics = evaluate_model(model, test_loader, device, criterion)
    
    print("📊 Результаты на тестовом наборе:")
    print(f"  Test Loss: {test_metrics['loss']:.4f}")
    print(f"  Cleanliness Accuracy: {test_metrics['cleanliness_accuracy']:.4f}")
    print(f"  Damage Accuracy: {test_metrics['damage_accuracy']:.4f}")
    
    # Строим графики обучения
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # График потерь
    ax1.plot(train_losses, label='Train Loss')
    ax1.plot(val_losses, label='Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.set_title('Training Progress - Loss')
    
    # График точности
    ax2.plot(train_accuracies, label='Train Accuracy')
    ax2.plot(val_accuracies, label='Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.set_title('Training Progress - Accuracy')
    
    # Confusion Matrix для чистоты
    cm_clean = confusion_matrix(test_metrics['cleanliness_labels'], test_metrics['cleanliness_preds'])
    sns.heatmap(cm_clean, annot=True, fmt='d', ax=ax3, 
                xticklabels=['Dirty', 'Clean'], yticklabels=['Dirty', 'Clean'])
    ax3.set_title('Confusion Matrix - Cleanliness')
    ax3.set_xlabel('Predicted')
    ax3.set_ylabel('Actual')
    
    # Confusion Matrix для повреждений
    cm_damage = confusion_matrix(test_metrics['damage_labels'], test_metrics['damage_preds'])
    sns.heatmap(cm_damage, annot=True, fmt='d', ax=ax4,
                xticklabels=['Damaged', 'Intact'], yticklabels=['Damaged', 'Intact'])
    ax4.set_title('Confusion Matrix - Damage')
    ax4.set_xlabel('Predicted')
    ax4.set_ylabel('Actual')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'training_results.png', dpi=300, bbox_inches='tight')
    
    # Сохраняем метрики в файл
    metrics_report = {
        'final_train_loss': avg_train_loss,
        'final_val_loss': val_metrics['loss'],
        'test_loss': test_metrics['loss'],
        'test_cleanliness_accuracy': test_metrics['cleanliness_accuracy'],
        'test_damage_accuracy': test_metrics['damage_accuracy'],
        'training_epochs': epochs,
        'batch_size': batch_size,
        'learning_rate': learning_rate
    }
    
    with open(output_dir / 'training_metrics.json', 'w') as f:
        json.dump(metrics_report, f, indent=2)
    
    print(f"✅ Обучение завершено! Результаты сохранены в {output_dir}")
    return model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обучение классификатора состояния автомобилей")
    parser.add_argument("--data-path", required=True, help="Путь к датасету RoboFlow")
    parser.add_argument("--output-dir", default="./trained_models", help="Папка для сохранения модели")
    parser.add_argument("--epochs", type=int, default=50, help="Количество эпох")
    parser.add_argument("--batch-size", type=int, default=32, help="Размер батча")
    parser.add_argument("--lr", type=float, default=0.001, help="Скорость обучения")
    
    args = parser.parse_args()
    
    train_model(
        data_path=args.data_path,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr
    )
