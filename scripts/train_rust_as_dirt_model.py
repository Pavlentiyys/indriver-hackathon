#!/usr/bin/env python3
"""
Training script for RustAsDirtClassifier

This script implements the "rust as dirt" approach where:
- Rust images are labeled as dirty
- Scratch/dent images are labeled as damaged  
- Normal images are labeled as clean and intact

Class mapping:
0: clean_intact (normal images without any defects)
1: clean_damaged (scratches/dents without rust)
2: dirty_intact (rust without other damage)
3: dirty_damaged (rust + scratches/dents)
"""

import os
import sys
import argparse
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from models.rust_as_dirt_classifier import RustAsDirtClassifier

class CarConditionDataset(Dataset):
    """Dataset for car condition classification with rust-as-dirt logic"""
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        label = self.labels[idx]
        return image, label

def load_yolo_datasets_with_rust_logic(dataset_dir):
    """
    Load YOLO datasets and apply rust-as-dirt labeling logic
    
    Returns:
        train_paths, train_labels, val_paths, val_labels, test_paths, test_labels
    """
    datasets = ['car-scratch', 'car-scratch-and-dent', 'rust-and-scrach']
    
    all_train_paths = []
    all_train_labels = []
    all_val_paths = []
    all_val_labels = []
    all_test_paths = []
    all_test_labels = []
    
    for dataset_name in datasets:
        dataset_path = os.path.join(dataset_dir, dataset_name)
        
        # Load splits
        for split in ['train', 'valid', 'test']:
            images_dir = os.path.join(dataset_path, split, 'images')
            labels_dir = os.path.join(dataset_path, split, 'labels')
            
            if not os.path.exists(images_dir):
                continue
                
            image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            for image_file in image_files:
                image_path = os.path.join(images_dir, image_file)
                label_file = image_file.rsplit('.', 1)[0] + '.txt'
                label_path = os.path.join(labels_dir, label_file)
                
                # Determine label based on dataset and YOLO annotations
                label = determine_rust_dirt_label(dataset_name, label_path)
                
                if split == 'train':
                    all_train_paths.append(image_path)
                    all_train_labels.append(label)
                elif split == 'valid':
                    all_val_paths.append(image_path)
                    all_val_labels.append(label)
                else:  # test
                    all_test_paths.append(image_path)
                    all_test_labels.append(label)
    
    print(f"Loaded datasets with rust-as-dirt logic:")
    print(f"Train: {len(all_train_paths)} images")
    print(f"Validation: {len(all_val_paths)} images")
    print(f"Test: {len(all_test_paths)} images")
    
    return (all_train_paths, all_train_labels, 
            all_val_paths, all_val_labels,
            all_test_paths, all_test_labels)

def determine_rust_dirt_label(dataset_name, label_path):
    """
    Determine label based on dataset type and YOLO annotations
    
    Logic:
    - rust-and-scrach dataset: always dirty (2 or 3)
    - car-scratch/car-scratch-and-dent: check for damage (0 or 1)
    - If label file doesn't exist or is empty: clean_intact (0)
    """
    has_damage = False
    is_rust_dataset = 'rust' in dataset_name.lower()
    
    # Check if there are any annotations (damage indicators)
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            content = f.read().strip()
            if content:  # File is not empty
                has_damage = True
    
    # Apply rust-as-dirt logic
    if is_rust_dataset:
        # Rust dataset - always dirty
        if has_damage:
            return 3  # dirty_damaged (rust + possible other damage)
        else:
            return 2  # dirty_intact (rust only)
    else:
        # Scratch/dent datasets - clean but possibly damaged
        if has_damage:
            return 1  # clean_damaged (scratches/dents without rust)
        else:
            return 0  # clean_intact (no defects)

def get_transforms():
    """Get training and validation transforms"""
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def train_model(model, train_loader, val_loader, num_epochs, device, output_dir):
    """Train the rust-as-dirt classifier"""
    
    # Loss function with class weights to handle imbalance
    class_weights = torch.tensor([1.0, 2.0, 3.0, 4.0]).to(device)  # Higher weight for rare classes
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Optimizer with different learning rates for backbone and classifier
    backbone_params = []
    classifier_params = []
    
    for name, param in model.named_parameters():
        if 'backbone' in name:
            backbone_params.append(param)
        else:
            classifier_params.append(param)
    
    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': 1e-5},  # Lower LR for pretrained backbone
        {'params': classifier_params, 'lr': 1e-3}  # Higher LR for new classifier
    ], weight_decay=0.01)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # Training history
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    early_stopping_patience = 10
    
    print("Starting training...")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for batch_idx, (data, target) in enumerate(train_pbar):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            train_total += target.size(0)
            train_correct += (predicted == target).sum().item()
            
            # Update progress bar
            train_pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100.*train_correct/train_total:.2f}%'
            })
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]")
            for data, target in val_pbar:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)
                
                val_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                val_total += target.size(0)
                val_correct += (predicted == target).sum().item()
                
                val_pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100.*val_correct/val_total:.2f}%'
                })
        
        # Calculate epoch averages
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        train_acc = 100. * train_correct / train_total
        val_acc = 100. * val_correct / val_total
        
        # Store history
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)
        
        # Learning rate scheduling
        scheduler.step(avg_val_loss)
        
        print(f"Epoch {epoch+1}/{num_epochs}:")
        print(f"  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        # Early stopping and best model saving
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            
            # Save best model
            torch.save({
                'model_state_dict': best_model_state,
                'epoch': epoch,
                'val_loss': best_val_loss,
                'val_acc': val_acc,
                'class_names': model.class_names
            }, os.path.join(output_dir, 'best_model.pth'))
            print(f"  New best model saved! Val Loss: {best_val_loss:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    # Save training history
    history = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accuracies': train_accuracies,
        'val_accuracies': val_accuracies
    }
    
    with open(os.path.join(output_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    # Plot training progress
    plot_training_progress(history, output_dir)
    
    return model, history

def plot_training_progress(history, output_dir):
    """Plot and save training progress"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss plot
    ax1.plot(history['train_losses'], label='Train Loss', marker='o')
    ax1.plot(history['val_losses'], label='Validation Loss', marker='s')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy plot
    ax2.plot(history['train_accuracies'], label='Train Accuracy', marker='o')
    ax2.plot(history['val_accuracies'], label='Validation Accuracy', marker='s')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_progress.png'), dpi=300, bbox_inches='tight')
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Train RustAsDirtClassifier')
    parser.add_argument('--dataset-dir', type=str, default='./dataset', 
                        help='Path to dataset directory')
    parser.add_argument('--output-dir', type=str, default='./trained_models_rust_as_dirt',
                        help='Output directory for trained model')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load datasets
    print("Loading datasets with rust-as-dirt logic...")
    (train_paths, train_labels, 
     val_paths, val_labels,
     test_paths, test_labels) = load_yolo_datasets_with_rust_logic(args.dataset_dir)
    
    # Print class distribution
    print("\nClass distribution:")
    class_names = ['clean_intact', 'clean_damaged', 'dirty_intact', 'dirty_damaged']
    for split_name, labels in [('Train', train_labels), ('Val', val_labels), ('Test', test_labels)]:
        label_counts = np.bincount(labels, minlength=4)
        print(f"{split_name}:")
        for i, (name, count) in enumerate(zip(class_names, label_counts)):
            percentage = count / len(labels) * 100 if len(labels) > 0 else 0
            print(f"  {name}: {count} ({percentage:.1f}%)")
    
    # Get transforms
    train_transform, val_transform = get_transforms()
    
    # Create datasets
    train_dataset = CarConditionDataset(train_paths, train_labels, train_transform)
    val_dataset = CarConditionDataset(val_paths, val_labels, val_transform)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, 
                             shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, 
                           shuffle=False, num_workers=4, pin_memory=True)
    
    # Create model
    print("Creating RustAsDirtClassifier...")
    model = RustAsDirtClassifier(num_classes=4, dropout_rate=0.5)
    model = model.to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train model
    model, history = train_model(model, train_loader, val_loader, 
                                args.epochs, device, args.output_dir)
    
    print(f"\nTraining completed! Best model saved to {args.output_dir}/best_model.pth")
    print(f"Training history saved to {args.output_dir}/training_history.json")

if __name__ == "__main__":
    main()
