"""
Train car condition model with heuristic for cleanliness detection.
Cleanliness logic: dirty if 'dirt' class present, otherwise clean.
Damage logic: damaged if any damage class (scratch, dent, rust) present, otherwise intact.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import os
import yaml
import argparse
from pathlib import Path
import sys
from collections import Counter
import matplotlib.pyplot as plt
import json

# Add root directory to path
sys.path.append(str(Path(__file__).parent.parent))

class HeuristicCarDataset(Dataset):
    """
    Dataset with heuristic labeling:
    - Cleanliness: dirty if 'dirt' class present, otherwise clean
    - Damage: damaged if any damage class present, otherwise intact
    """
    
    def __init__(self, data_path, split='train', transform=None):
        self.data_path = data_path
        self.split = split
        self.transform = transform
        self.items = []
        
        # Damage classes mapping
        self.damage_classes = {
            'scratch', 'scracth', 'dent', 'dunt', 'rust'
        }
        
        # Load all datasets
        self._load_datasets()
        
        print(f"Loaded {len(self.items)} images for {split}")
        
        # Print statistics
        cleanliness_stats = Counter([item['cleanliness'] for item in self.items])
        damage_stats = Counter([item['damage'] for item in self.items])
        
        print(f"Cleanliness distribution: {dict(cleanliness_stats)}")
        print(f"Damage distribution: {dict(damage_stats)}")
    
    def _load_datasets(self):
        """Load all YOLO datasets with heuristic labeling"""
        
        datasets = ['car-scratch', 'car-scratch-and-dent', 'rust-and-scrach']
        
        for dataset_name in datasets:
            dataset_path = os.path.join(self.data_path, dataset_name)
            if not os.path.exists(dataset_path):
                print(f"Dataset {dataset_name} not found, skipping...")
                continue
                
            # Load data.yaml
            data_yaml = os.path.join(dataset_path, 'data.yaml')
            if not os.path.exists(data_yaml):
                print(f"data.yaml not found for {dataset_name}, skipping...")
                continue
                
            with open(data_yaml, 'r') as f:
                data_config = yaml.safe_load(f)
            
            class_names = data_config.get('names', [])
            print(f"\n{dataset_name} classes: {class_names}")
            
            # Load images and labels
            split_path = os.path.join(dataset_path, self.split)
            images_path = os.path.join(split_path, 'images')
            labels_path = os.path.join(split_path, 'labels')
            
            if not os.path.exists(images_path) or not os.path.exists(labels_path):
                print(f"Images or labels path not found for {dataset_name}/{self.split}")
                continue
            
            # Process each image
            for img_file in os.listdir(images_path):
                if not img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                    
                img_path = os.path.join(images_path, img_file)
                label_file = os.path.splitext(img_file)[0] + '.txt'
                label_path = os.path.join(labels_path, label_file)
                
                # Apply heuristic labeling
                cleanliness, damage = self._get_heuristic_labels(label_path, class_names)
                
                self.items.append({
                    'image_path': img_path,
                    'cleanliness': cleanliness,
                    'damage': damage,
                    'dataset': dataset_name
                })
    
    def _get_heuristic_labels(self, label_path, class_names):
        """
        Apply heuristic labeling based on YOLO annotations
        """
        cleanliness = 'clean'  # Default: clean
        damage = 'intact'      # Default: intact
        
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            present_classes = set()
            for line in lines:
                parts = line.strip().split()
                if parts:
                    class_id = int(parts[0])
                    if class_id < len(class_names):
                        class_name = class_names[class_id].lower()
                        present_classes.add(class_name)
            
            # Cleanliness heuristic: dirty if 'dirt' present
            if 'dirt' in present_classes:
                cleanliness = 'dirty'
            
            # Damage heuristic: damaged if any damage class present
            if present_classes.intersection(self.damage_classes):
                damage = 'damaged'
        
        return cleanliness, damage
    
    def __len__(self):
        return len(self.items)
    
    def __getitem__(self, idx):
        item = self.items[idx]
        
        # Load image
        image = Image.open(item['image_path']).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        # Convert labels to numbers
        cleanliness_label = 1 if item['cleanliness'] == 'clean' else 0
        damage_label = 1 if item['damage'] == 'intact' else 0
        
        return image, cleanliness_label, damage_label

class HeuristicCarConditionClassifier(nn.Module):
    """
    Car condition classifier with heuristic training
    """
    def __init__(self, num_classes_cleanliness=2, num_classes_damage=2, dropout_rate=0.5):
        super(HeuristicCarConditionClassifier, self).__init__()
        
        # Use EfficientNet backbone
        try:
            from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
            self.backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            backbone_features = 1280
        except:
            # Fallback to ResNet
            self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            backbone_features = 2048
            self.backbone.fc = nn.Identity()
        
        # Freeze early layers
        total_params = len(list(self.backbone.parameters()))
        freeze_until = int(total_params * 0.6)
        
        for i, param in enumerate(self.backbone.parameters()):
            if i < freeze_until:
                param.requires_grad = False
        
        # Cleanliness classifier
        self.cleanliness_classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.BatchNorm1d(backbone_features),
            nn.Dropout(dropout_rate),
            nn.Linear(backbone_features, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(256, num_classes_cleanliness)
        )
        
        # Damage classifier
        self.damage_classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.BatchNorm1d(backbone_features),
            nn.Dropout(dropout_rate),
            nn.Linear(backbone_features, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(256, num_classes_damage)
        )
    
    def forward(self, x):
        try:
            # For EfficientNet
            features = self.backbone.features(x)
        except:
            # For ResNet
            features = self.backbone(x)
            if len(features.shape) == 4:
                features = torch.mean(features, dim=[2, 3])
        
        cleanliness_pred = self.cleanliness_classifier(features if len(features.shape) == 4 else features.view(features.size(0), -1, 1, 1))
        damage_pred = self.damage_classifier(features if len(features.shape) == 4 else features.view(features.size(0), -1, 1, 1))
        
        return cleanliness_pred, damage_pred

def get_transforms():
    """Get data transforms"""
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def create_balanced_sampler(dataset):
    """Create balanced sampler for both tasks"""
    
    # Combine both labels for balancing
    combined_labels = []
    for i in range(len(dataset)):
        _, clean_label, damage_label = dataset[i]
        # Create combined label: clean_intact=0, clean_damaged=1, dirty_intact=2, dirty_damaged=3
        combined_label = clean_label * 2 + damage_label
        combined_labels.append(combined_label)
    
    class_counts = Counter(combined_labels)
    class_weights = {cls: 1.0/count for cls, count in class_counts.items()}
    sample_weights = [class_weights[label] for label in combined_labels]
    
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

def train_heuristic_model(data_path, epochs=30, batch_size=16, lr=0.001, output_dir='./trained_models_heuristic'):
    """Train heuristic car condition model"""
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get transforms
    train_transform, val_transform = get_transforms()
    
    # Create datasets
    train_dataset = HeuristicCarDataset(data_path, 'train', train_transform)
    val_dataset = HeuristicCarDataset(data_path, 'valid', val_transform)
    
    # Create samplers
    train_sampler = create_balanced_sampler(train_dataset)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        sampler=train_sampler,
        num_workers=4 if torch.cuda.is_available() else 0
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=4 if torch.cuda.is_available() else 0
    )
    
    # Create model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = HeuristicCarConditionClassifier(dropout_rate=0.5)
    model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
    
    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    print(f"Starting training on {device}")
    print(f"Train dataset: {len(train_dataset)} images")
    print(f"Val dataset: {len(val_dataset)} images")
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct_clean = 0
        train_correct_damage = 0
        train_total = 0
        
        for batch_idx, (images, clean_labels, damage_labels) in enumerate(train_loader):
            images = images.to(device)
            clean_labels = clean_labels.to(device)
            damage_labels = damage_labels.to(device)
            
            optimizer.zero_grad()
            
            clean_pred, damage_pred = model(images)
            
            clean_loss = criterion(clean_pred, clean_labels)
            damage_loss = criterion(damage_pred, damage_labels)
            loss = clean_loss + damage_loss
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            # Calculate accuracy
            _, clean_predicted = torch.max(clean_pred.data, 1)
            _, damage_predicted = torch.max(damage_pred.data, 1)
            
            train_total += clean_labels.size(0)
            train_correct_clean += (clean_predicted == clean_labels).sum().item()
            train_correct_damage += (damage_predicted == damage_labels).sum().item()
            
            if batch_idx % 50 == 0:
                print(f'Epoch {epoch+1}/{epochs}, Batch {batch_idx}/{len(train_loader)}, '
                      f'Loss: {loss.item():.4f}')
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct_clean = 0
        val_correct_damage = 0
        val_total = 0
        
        with torch.no_grad():
            for images, clean_labels, damage_labels in val_loader:
                images = images.to(device)
                clean_labels = clean_labels.to(device)
                damage_labels = damage_labels.to(device)
                
                clean_pred, damage_pred = model(images)
                
                clean_loss = criterion(clean_pred, clean_labels)
                damage_loss = criterion(damage_pred, damage_labels)
                loss = clean_loss + damage_loss
                
                val_loss += loss.item()
                
                # Calculate accuracy
                _, clean_predicted = torch.max(clean_pred.data, 1)
                _, damage_predicted = torch.max(damage_pred.data, 1)
                
                val_total += clean_labels.size(0)
                val_correct_clean += (clean_predicted == clean_labels).sum().item()
                val_correct_damage += (damage_predicted == damage_labels).sum().item()
        
        # Calculate averages
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        train_acc_clean = 100 * train_correct_clean / train_total
        train_acc_damage = 100 * train_correct_damage / train_total
        val_acc_clean = 100 * val_correct_clean / val_total
        val_acc_damage = 100 * val_correct_damage / val_total
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_accs.append((train_acc_clean + train_acc_damage) / 2)
        val_accs.append((val_acc_clean + val_acc_damage) / 2)
        
        print(f'Epoch {epoch+1}/{epochs}:')
        print(f'  Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}')
        print(f'  Train Clean Acc: {train_acc_clean:.2f}%, Train Damage Acc: {train_acc_damage:.2f}%')
        print(f'  Val Clean Acc: {val_acc_clean:.2f}%, Val Damage Acc: {val_acc_damage:.2f}%')
        
        # Learning rate scheduling
        scheduler.step(avg_val_loss)
        
        # Early stopping and best model saving
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            
            # Save best model
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'train_acc_clean': train_acc_clean,
                'train_acc_damage': train_acc_damage,
                'val_acc_clean': val_acc_clean,
                'val_acc_damage': val_acc_damage,
            }, os.path.join(output_dir, 'best_model.pth'))
            
            print(f'  ✅ New best model saved! Val Loss: {avg_val_loss:.4f}')
        else:
            patience_counter += 1
            
        if patience_counter >= 5:
            print(f'🛑 Early stopping at epoch {epoch+1}')
            break
    
    # Save training progress
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='Train Acc')
    plt.plot(val_accs, label='Val Acc')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'heuristic_training_progress.png'))
    plt.close()
    
    # Save training info
    training_info = {
        'final_epoch': epoch + 1,
        'best_val_loss': best_val_loss,
        'train_dataset_size': len(train_dataset),
        'val_dataset_size': len(val_dataset),
        'final_train_loss': avg_train_loss,
        'final_val_loss': avg_val_loss,
        'final_train_acc_clean': train_acc_clean,
        'final_train_acc_damage': train_acc_damage,
        'final_val_acc_clean': val_acc_clean,
        'final_val_acc_damage': val_acc_damage,
    }
    
    with open(os.path.join(output_dir, 'heuristic_training_info.json'), 'w') as f:
        json.dump(training_info, f, indent=2)
    
    print(f'✅ Training completed! Best model saved in {output_dir}')
    print(f'📊 Training progress plot saved as heuristic_training_progress.png')

def main():
    parser = argparse.ArgumentParser(description='Train heuristic car condition model')
    parser.add_argument('--data-path', default='./dataset', help='Path to datasets')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--output-dir', default='./trained_models_heuristic', 
                       help='Output directory for trained model')
    
    args = parser.parse_args()
    
    train_heuristic_model(
        data_path=args.data_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        output_dir=args.output_dir
    )

if __name__ == '__main__':
    main()
