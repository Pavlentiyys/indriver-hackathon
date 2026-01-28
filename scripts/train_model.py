"""
Training script for Car Condition Classifier

This script trains the neural network on a real dataset of car images
with annotations for cleanliness and damage conditions.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import argparse
import logging
from tqdm import tqdm
import json
from pathlib import Path

from models.car_classifier import CarConditionClassifier

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CarConditionDataset(Dataset):
    """
    Dataset class for car condition images with cleanliness and damage labels.
    
    Expected CSV format:
    image_path,cleanliness,damage
    path/to/image1.jpg,clean,intact
    path/to/image2.jpg,dirty,damaged
    """
    
    def __init__(self, csv_file, root_dir, transform=None):
        """
        Args:
            csv_file (string): Path to csv file with annotations
            root_dir (string): Directory with all the images
            transform (callable, optional): Optional transform to be applied on a sample
        """
        self.annotations = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform
        
        # Create label mappings
        self.cleanliness_mapping = {'clean': 0, 'dirty': 1}
        self.damage_mapping = {'intact': 0, 'damaged': 1}
        
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        img_name = os.path.join(self.root_dir, self.annotations.iloc[idx, 0])
        image = Image.open(img_name).convert('RGB')
        
        # Get labels
        cleanliness = self.cleanliness_mapping[self.annotations.iloc[idx, 1]]
        damage = self.damage_mapping[self.annotations.iloc[idx, 2]]
        
        if self.transform:
            image = self.transform(image)
        
        return {
            'image': image,
            'cleanliness': torch.tensor(cleanliness, dtype=torch.long),
            'damage': torch.tensor(damage, dtype=torch.long)
        }


def get_transforms(input_size=224):
    """Get data transforms for training and validation"""
    
    train_transforms = transforms.Compose([
        transforms.Resize((input_size + 32, input_size + 32)),
        transforms.RandomCrop(input_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transforms = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transforms, val_transforms


class MultiTaskLoss(nn.Module):
    """Multi-task loss for cleanliness and damage classification"""
    
    def __init__(self, cleanliness_weight=1.0, damage_weight=1.0):
        super(MultiTaskLoss, self).__init__()
        self.cleanliness_weight = cleanliness_weight
        self.damage_weight = damage_weight
        self.criterion = nn.CrossEntropyLoss()
    
    def forward(self, predictions, targets):
        cleanliness_loss = self.criterion(predictions['cleanliness'], targets['cleanliness'])
        damage_loss = self.criterion(predictions['damage'], targets['damage'])
        
        total_loss = (self.cleanliness_weight * cleanliness_loss + 
                     self.damage_weight * damage_loss)
        
        return {
            'total_loss': total_loss,
            'cleanliness_loss': cleanliness_loss,
            'damage_loss': damage_loss
        }


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, 
                num_epochs, device, save_dir):
    """Train the model"""
    
    best_val_acc = 0.0
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    
    for epoch in range(num_epochs):
        logger.info(f'Epoch {epoch+1}/{num_epochs}')
        logger.info('-' * 10)
        
        # Training phase
        model.train()
        running_loss = 0.0
        cleanliness_correct = 0
        damage_correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f'Training Epoch {epoch+1}')
        for batch in pbar:
            images = batch['image'].to(device)
            cleanliness_labels = batch['cleanliness'].to(device)
            damage_labels = batch['damage'].to(device)
            
            optimizer.zero_grad()
            
            outputs = model(images)
            targets = {
                'cleanliness': cleanliness_labels,
                'damage': damage_labels
            }
            
            loss_dict = criterion(outputs, targets)
            loss = loss_dict['total_loss']
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            # Calculate accuracies
            _, cleanliness_pred = torch.max(outputs['cleanliness'], 1)
            _, damage_pred = torch.max(outputs['damage'], 1)
            
            cleanliness_correct += (cleanliness_pred == cleanliness_labels).sum().item()
            damage_correct += (damage_pred == damage_labels).sum().item()
            total += cleanliness_labels.size(0)
            
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Clean Acc': f'{100 * cleanliness_correct / total:.2f}%',
                'Damage Acc': f'{100 * damage_correct / total:.2f}%'
            })
        
        epoch_loss = running_loss / len(train_loader)
        cleanliness_acc = 100 * cleanliness_correct / total
        damage_acc = 100 * damage_correct / total
        overall_acc = (cleanliness_acc + damage_acc) / 2
        
        train_losses.append(epoch_loss)
        train_accuracies.append(overall_acc)
        
        logger.info(f'Train Loss: {epoch_loss:.4f}')
        logger.info(f'Train Cleanliness Acc: {cleanliness_acc:.2f}%')
        logger.info(f'Train Damage Acc: {damage_acc:.2f}%')
        logger.info(f'Train Overall Acc: {overall_acc:.2f}%')
        
        # Validation phase
        model.eval()
        val_running_loss = 0.0
        val_cleanliness_correct = 0
        val_damage_correct = 0
        val_total = 0
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f'Validation Epoch {epoch+1}')
            for batch in pbar:
                images = batch['image'].to(device)
                cleanliness_labels = batch['cleanliness'].to(device)
                damage_labels = batch['damage'].to(device)
                
                outputs = model(images)
                targets = {
                    'cleanliness': cleanliness_labels,
                    'damage': damage_labels
                }
                
                loss_dict = criterion(outputs, targets)
                loss = loss_dict['total_loss']
                
                val_running_loss += loss.item()
                
                _, cleanliness_pred = torch.max(outputs['cleanliness'], 1)
                _, damage_pred = torch.max(outputs['damage'], 1)
                
                val_cleanliness_correct += (cleanliness_pred == cleanliness_labels).sum().item()
                val_damage_correct += (damage_pred == damage_labels).sum().item()
                val_total += cleanliness_labels.size(0)
        
        val_epoch_loss = val_running_loss / len(val_loader)
        val_cleanliness_acc = 100 * val_cleanliness_correct / val_total
        val_damage_acc = 100 * val_damage_correct / val_total
        val_overall_acc = (val_cleanliness_acc + val_damage_acc) / 2
        
        val_losses.append(val_epoch_loss)
        val_accuracies.append(val_overall_acc)
        
        logger.info(f'Val Loss: {val_epoch_loss:.4f}')
        logger.info(f'Val Cleanliness Acc: {val_cleanliness_acc:.2f}%')
        logger.info(f'Val Damage Acc: {val_damage_acc:.2f}%')
        logger.info(f'Val Overall Acc: {val_overall_acc:.2f}%')
        
        # Save best model
        if val_overall_acc > best_val_acc:
            best_val_acc = val_overall_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc,
                'train_losses': train_losses,
                'val_losses': val_losses,
                'train_accuracies': train_accuracies,
                'val_accuracies': val_accuracies
            }, os.path.join(save_dir, 'best_model.pth'))
            
            logger.info(f'New best model saved with validation accuracy: {best_val_acc:.2f}%')
        
        # Step scheduler
        scheduler.step(val_epoch_loss)
        
        logger.info('')
    
    return {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accuracies': train_accuracies,
        'val_accuracies': val_accuracies,
        'best_val_acc': best_val_acc
    }


def evaluate_model(model, test_loader, device):
    """Evaluate model on test set"""
    model.eval()
    
    all_cleanliness_true = []
    all_cleanliness_pred = []
    all_damage_true = []
    all_damage_pred = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Testing'):
            images = batch['image'].to(device)
            cleanliness_labels = batch['cleanliness'].to(device)
            damage_labels = batch['damage'].to(device)
            
            outputs = model(images)
            
            _, cleanliness_pred = torch.max(outputs['cleanliness'], 1)
            _, damage_pred = torch.max(outputs['damage'], 1)
            
            all_cleanliness_true.extend(cleanliness_labels.cpu().numpy())
            all_cleanliness_pred.extend(cleanliness_pred.cpu().numpy())
            all_damage_true.extend(damage_labels.cpu().numpy())
            all_damage_pred.extend(damage_pred.cpu().numpy())
    
    # Print classification reports
    print("\nCleanliness Classification Report:")
    print(classification_report(all_cleanliness_true, all_cleanliness_pred, 
                              target_names=['clean', 'dirty']))
    
    print("\nDamage Classification Report:")
    print(classification_report(all_damage_true, all_damage_pred, 
                              target_names=['intact', 'damaged']))
    
    # Print confusion matrices
    print("\nCleanliness Confusion Matrix:")
    print(confusion_matrix(all_cleanliness_true, all_cleanliness_pred))
    
    print("\nDamage Confusion Matrix:")
    print(confusion_matrix(all_damage_true, all_damage_pred))


def main():
    parser = argparse.ArgumentParser(description='Train Car Condition Classifier')
    parser.add_argument('--data-csv', required=True, help='Path to CSV file with annotations')
    parser.add_argument('--data-dir', required=True, help='Directory containing images')
    parser.add_argument('--output-dir', default='./trained_models', help='Output directory for models')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test set size')
    parser.add_argument('--val-size', type=float, default=0.2, help='Validation set size')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--resume', help='Path to checkpoint to resume training')
    
    args = parser.parse_args()
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Using device: {device}')
    
    # Load data
    logger.info('Loading dataset...')
    df = pd.read_csv(args.data_csv)
    
    # Split data
    train_df, test_df = train_test_split(df, test_size=args.test_size, 
                                        random_state=args.seed, stratify=df[['cleanliness', 'damage']])
    train_df, val_df = train_test_split(train_df, test_size=args.val_size, 
                                       random_state=args.seed, stratify=train_df[['cleanliness', 'damage']])
    
    logger.info(f'Train samples: {len(train_df)}')
    logger.info(f'Validation samples: {len(val_df)}')
    logger.info(f'Test samples: {len(test_df)}')
    
    # Save splits
    train_df.to_csv(os.path.join(args.output_dir, 'train_split.csv'), index=False)
    val_df.to_csv(os.path.join(args.output_dir, 'val_split.csv'), index=False)
    test_df.to_csv(os.path.join(args.output_dir, 'test_split.csv'), index=False)
    
    # Get transforms
    train_transforms, val_transforms = get_transforms()
    
    # Create datasets
    train_dataset = CarConditionDataset(
        csv_file=os.path.join(args.output_dir, 'train_split.csv'),
        root_dir=args.data_dir,
        transform=train_transforms
    )
    
    val_dataset = CarConditionDataset(
        csv_file=os.path.join(args.output_dir, 'val_split.csv'),
        root_dir=args.data_dir,
        transform=val_transforms
    )
    
    test_dataset = CarConditionDataset(
        csv_file=os.path.join(args.output_dir, 'test_split.csv'),
        root_dir=args.data_dir,
        transform=val_transforms
    )
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, 
                             shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, 
                           shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, 
                            shuffle=False, num_workers=4)
    
    # Create model
    model = CarConditionClassifier(pretrained=True)
    model.to(device)
    
    # Loss and optimizer
    criterion = MultiTaskLoss(cleanliness_weight=1.0, damage_weight=1.0)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    
    start_epoch = 0
    if args.resume:
        logger.info(f'Resuming training from {args.resume}')
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
    
    # Train model
    logger.info('Starting training...')
    history = train_model(model, train_loader, val_loader, criterion, optimizer, 
                         scheduler, args.epochs, device, args.output_dir)
    
    # Save final model
    torch.save({
        'model_state_dict': model.state_dict(),
        'history': history
    }, os.path.join(args.output_dir, 'final_model.pth'))
    
    # Save training history
    with open(os.path.join(args.output_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    # Evaluate on test set
    logger.info('Evaluating on test set...')
    evaluate_model(model, test_loader, device)
    
    logger.info('Training completed!')


if __name__ == '__main__':
    main()
