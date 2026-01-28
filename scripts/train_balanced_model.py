"""
Balanced training script with better heuristics
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import os
import yaml
import argparse
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np

# Import base model
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from scripts.train_heuristic_model import HeuristicCarConditionClassifier


class BalancedYOLODataset(Dataset):
    """
    Dataset with better balance between clean/dirty
    """
    
    def __init__(self, data_path, split='train', transform=None):
        self.data_path = data_path
        self.split = split
        self.transform = transform
        self.items = []
        
        # More aggressive damage classes for "dirty" classification
        self.damage_classes = {
            'scratch', 'dent', 'rust', 'scracth', 'dunt',  # Original damage
            'dirt'  # Explicit dirt
        }
        
        self._load_datasets()
        self._print_stats()
    
    def _load_datasets(self):
        """Load datasets with improved heuristics"""
        
        datasets = ['car-scratch', 'car-scratch-and-dent', 'rust-and-scrach']
        
        for dataset_name in datasets:
            dataset_path = os.path.join(self.data_path, dataset_name)
            if not os.path.exists(dataset_path):
                continue
                
            data_yaml = os.path.join(dataset_path, 'data.yaml')
            if not os.path.exists(data_yaml):
                continue
                
            with open(data_yaml, 'r') as f:
                data_config = yaml.safe_load(f)
            
            class_names = data_config.get('names', [])
            split_path = os.path.join(dataset_path, self.split)
            images_path = os.path.join(split_path, 'images')
            labels_path = os.path.join(split_path, 'labels')
            
            if not os.path.exists(images_path) or not os.path.exists(labels_path):
                continue
            
            # Process images
            for img_file in os.listdir(images_path):
                if not img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                    
                img_path = os.path.join(images_path, img_file)
                label_file = os.path.splitext(img_file)[0] + '.txt'
                label_path = os.path.join(labels_path, label_file)
                
                cleanliness, damage = self._get_balanced_labels(label_path, class_names)
                
                self.items.append({
                    'image_path': img_path,
                    'cleanliness': cleanliness,
                    'damage': damage,
                    'dataset': dataset_name
                })
    
    def _get_balanced_labels(self, label_path, class_names):
        """
        Improved heuristics for better balance
        """
        cleanliness = 'clean'
        damage = 'intact'
        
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
            
            # More aggressive cleanliness logic
            # Dirty if ANY damage class is present (not just dirt)
            if present_classes.intersection(self.damage_classes):
                cleanliness = 'dirty'  # Consider ANY damage as "dirty"
            
            # Damage logic stays the same
            damage_specific = {'scratch', 'dent', 'rust', 'scracth', 'dunt'}
            if present_classes.intersection(damage_specific):
                damage = 'damaged'
        
        return cleanliness, damage
    
    def _print_stats(self):
        """Print dataset statistics"""
        cleanliness_stats = Counter([item['cleanliness'] for item in self.items])
        damage_stats = Counter([item['damage'] for item in self.items])
        
        print(f"\n{self.split.upper()} Dataset Statistics:")
        print(f"Total images: {len(self.items)}")
        print(f"Cleanliness: {dict(cleanliness_stats)}")
        print(f"Damage: {dict(damage_stats)}")
        
        # Calculate percentages
        total = len(self.items)
        if total > 0:
            clean_pct = cleanliness_stats['clean'] / total * 100
            dirty_pct = cleanliness_stats['dirty'] / total * 100
            print(f"Clean: {clean_pct:.1f}%, Dirty: {dirty_pct:.1f}%")
    
    def __len__(self):
        return len(self.items)
    
    def __getitem__(self, idx):
        item = self.items[idx]
        
        image = Image.open(item['image_path']).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        cleanliness_label = 1 if item['cleanliness'] == 'clean' else 0
        damage_label = 1 if item['damage'] == 'intact' else 0
        
        return image, cleanliness_label, damage_label


def create_balanced_dataloaders(data_path, batch_size=8):
    """Create balanced dataloaders"""
    
    # Transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Datasets
    train_dataset = BalancedYOLODataset(data_path, 'train', train_transform)
    val_dataset = BalancedYOLODataset(data_path, 'valid', val_transform)
    
    # Balanced sampler for training
    cleanliness_labels = [1 if item['cleanliness'] == 'clean' else 0 for item in train_dataset.items]
    class_counts = Counter(cleanliness_labels)
    
    # Weights inversely proportional to class frequency
    weights = []
    for label in cleanliness_labels:
        weights.append(1.0 / class_counts[label])
    
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
    
    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return train_loader, val_loader


def train_balanced_model(data_path, epochs=20, batch_size=8, lr=0.001):
    """Train balanced model"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dataloaders
    train_loader, val_loader = create_balanced_dataloaders(data_path, batch_size)
    
    # Model
    model = HeuristicCarConditionClassifier(dropout_rate=0.5)
    model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    
    # Training loop
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        train_correct_clean = 0
        train_correct_damage = 0
        train_total = 0
        
        for batch_idx, (images, clean_labels, damage_labels) in enumerate(train_loader):
            images = images.to(device)
            clean_labels = clean_labels.to(device)
            damage_labels = damage_labels.to(device)
            
            optimizer.zero_grad()
            
            clean_pred, damage_pred = model(images)
            
            loss_clean = criterion(clean_pred, clean_labels)
            loss_damage = criterion(damage_pred, damage_labels)
            loss = loss_clean + loss_damage
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_correct_clean += (clean_pred.argmax(1) == clean_labels).sum().item()
            train_correct_damage += (damage_pred.argmax(1) == damage_labels).sum().item()
            train_total += clean_labels.size(0)
            
            if batch_idx % 50 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}")
        
        # Validation
        model.eval()
        val_loss = 0
        val_correct_clean = 0
        val_correct_damage = 0
        val_total = 0
        
        with torch.no_grad():
            for images, clean_labels, damage_labels in val_loader:
                images = images.to(device)
                clean_labels = clean_labels.to(device)
                damage_labels = damage_labels.to(device)
                
                clean_pred, damage_pred = model(images)
                
                loss_clean = criterion(clean_pred, clean_labels)
                loss_damage = criterion(damage_pred, damage_labels)
                loss = loss_clean + loss_damage
                
                val_loss += loss.item()
                val_correct_clean += (clean_pred.argmax(1) == clean_labels).sum().item()
                val_correct_damage += (damage_pred.argmax(1) == damage_labels).sum().item()
                val_total += clean_labels.size(0)
        
        # Calculate metrics
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        train_acc_clean = train_correct_clean / train_total
        train_acc_damage = train_correct_damage / train_total
        val_acc_clean = val_correct_clean / val_total
        val_acc_damage = val_correct_damage / val_total
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append((train_acc_clean + train_acc_damage) / 2)
        val_accs.append((val_acc_clean + val_acc_damage) / 2)
        
        print(f"Epoch {epoch+1}/{epochs}:")
        print(f"  Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        print(f"  Train Clean Acc: {train_acc_clean:.2%}, Train Damage Acc: {train_acc_damage:.2%}")
        print(f"  Val Clean Acc: {val_acc_clean:.2%}, Val Damage Acc: {val_acc_damage:.2%}")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Scheduler step
        scheduler.step(val_loss)
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            # Save best model
            os.makedirs('./trained_models_balanced', exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'train_acc_clean': train_acc_clean,
                'train_acc_damage': train_acc_damage,
                'val_acc_clean': val_acc_clean,
                'val_acc_damage': val_acc_damage
            }, './trained_models_balanced/best_model.pth')
        else:
            patience_counter += 1
            
        if patience_counter >= 5:
            print(f"🛑 Early stopping at epoch {epoch+1}")
            break
    
    # Save training plot
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='Train Acc')
    plt.plot(val_accs, label='Val Acc')
    plt.title('Training Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('./trained_models_balanced/balanced_training_progress.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("✅ Balanced training completed!")
    print("📊 Results saved in ./trained_models_balanced/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train balanced car condition classifier')
    parser.add_argument('--data-path', default='./dataset', help='Path to YOLO datasets')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    
    args = parser.parse_args()
    
    train_balanced_model(args.data_path, args.epochs, args.batch_size, args.lr)
