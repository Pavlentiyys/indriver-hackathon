"""
Data preparation script for car condition dataset.

This script helps organize and prepare your dataset for training.
It can handle various dataset formats and create the required CSV annotation file.
"""

import os
import pandas as pd
import argparse
from pathlib import Path
import json
from PIL import Image
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def prepare_dataset_from_folders(data_dir, output_csv):
    """
    Prepare dataset from organized folder structure:
    
    data_dir/
    ├── clean_intact/
    ├── clean_damaged/
    ├── dirty_intact/
    └── dirty_damaged/
    """
    
    data_list = []
    
    folder_mapping = {
        'clean_intact': ('clean', 'intact'),
        'clean_damaged': ('clean', 'damaged'),
        'dirty_intact': ('dirty', 'intact'),
        'dirty_damaged': ('dirty', 'damaged')
    }
    
    for folder_name, (cleanliness, damage) in folder_mapping.items():
        folder_path = os.path.join(data_dir, folder_name)
        
        if not os.path.exists(folder_path):
            logger.warning(f"Folder {folder_path} not found, skipping...")
            continue
        
        for img_file in os.listdir(folder_path):
            if img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                rel_path = os.path.join(folder_name, img_file)
                data_list.append({
                    'image_path': rel_path,
                    'cleanliness': cleanliness,
                    'damage': damage
                })
    
    df = pd.DataFrame(data_list)
    df.to_csv(output_csv, index=False)
    
    logger.info(f"Created dataset with {len(df)} images")
    logger.info("Distribution:")
    logger.info(df.groupby(['cleanliness', 'damage']).size())
    
    return df


def prepare_dataset_from_annotations(annotations_file, images_dir, output_csv):
    """
    Prepare dataset from existing annotation file.
    
    Supports various annotation formats (JSON, CSV, etc.)
    """
    
    if annotations_file.endswith('.json'):
        with open(annotations_file, 'r') as f:
            annotations = json.load(f)
        
        data_list = []
        for item in annotations:
            # Adjust this based on your JSON structure
            data_list.append({
                'image_path': item['image_path'],
                'cleanliness': item.get('cleanliness', 'clean'),
                'damage': item.get('damage', 'intact')
            })
        
        df = pd.DataFrame(data_list)
    
    elif annotations_file.endswith('.csv'):
        df = pd.read_csv(annotations_file)
        # Ensure required columns exist
        required_cols = ['image_path', 'cleanliness', 'damage']
        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"CSV must contain columns: {required_cols}")
    
    else:
        raise ValueError("Unsupported annotation format. Use JSON or CSV.")
    
    # Validate image paths
    valid_data = []
    for _, row in df.iterrows():
        img_path = os.path.join(images_dir, row['image_path'])
        if os.path.exists(img_path):
            valid_data.append(row.to_dict())
        else:
            logger.warning(f"Image not found: {img_path}")
    
    df_valid = pd.DataFrame(valid_data)
    df_valid.to_csv(output_csv, index=False)
    
    logger.info(f"Created dataset with {len(df_valid)} valid images")
    logger.info("Distribution:")
    logger.info(df_valid.groupby(['cleanliness', 'damage']).size())
    
    return df_valid


def prepare_roboflow_dataset(dataset_dir, output_csv):
    """
    Prepare dataset from Roboflow export.
    
    Assumes Roboflow dataset structure with classes like:
    - rust
    - scratch  
    - clean
    etc.
    """
    
    data_list = []
    
    # Map Roboflow classes to our labels
    class_mapping = {
        'rust': ('dirty', 'damaged'),
        'scratch': ('clean', 'damaged'),
        'dent': ('clean', 'damaged'),
        'clean': ('clean', 'intact'),
        'dirty': ('dirty', 'intact'),
        # Add more mappings based on your dataset
    }
    
    # Look for images and annotations
    for root, dirs, files in os.walk(dataset_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(root, file)
                rel_path = os.path.relpath(img_path, dataset_dir)
                
                # Try to infer labels from folder structure or filename
                folder_name = os.path.basename(root)
                
                if folder_name in class_mapping:
                    cleanliness, damage = class_mapping[folder_name]
                else:
                    # Default classification - you may want to adjust this
                    if 'rust' in file.lower() or 'dirty' in file.lower():
                        cleanliness = 'dirty'
                    else:
                        cleanliness = 'clean'
                    
                    if 'scratch' in file.lower() or 'dent' in file.lower() or 'damage' in file.lower():
                        damage = 'damaged'
                    else:
                        damage = 'intact'
                
                data_list.append({
                    'image_path': rel_path,
                    'cleanliness': cleanliness,
                    'damage': damage
                })
    
    df = pd.DataFrame(data_list)
    df.to_csv(output_csv, index=False)
    
    logger.info(f"Created Roboflow dataset with {len(df)} images")
    logger.info("Distribution:")
    logger.info(df.groupby(['cleanliness', 'damage']).size())
    
    return df


def validate_dataset(csv_file, images_dir):
    """Validate the prepared dataset"""
    
    df = pd.read_csv(csv_file)
    
    logger.info("Dataset validation:")
    logger.info(f"Total images: {len(df)}")
    
    # Check class distribution
    logger.info("\nClass distribution:")
    logger.info(df.groupby(['cleanliness', 'damage']).size())
    
    # Check if images exist
    missing_images = []
    for _, row in df.iterrows():
        img_path = os.path.join(images_dir, row['image_path'])
        if not os.path.exists(img_path):
            missing_images.append(row['image_path'])
    
    if missing_images:
        logger.warning(f"Found {len(missing_images)} missing images")
        for img in missing_images[:10]:  # Show first 10
            logger.warning(f"Missing: {img}")
    else:
        logger.info("All images found ✓")
    
    # Check image formats and sizes
    sample_size = min(100, len(df))
    corrupted_images = []
    
    logger.info(f"Checking {sample_size} sample images...")
    for i, row in df.sample(sample_size).iterrows():
        img_path = os.path.join(images_dir, row['image_path'])
        try:
            with Image.open(img_path) as img:
                # Basic checks
                if img.size[0] < 100 or img.size[1] < 100:
                    logger.warning(f"Small image: {row['image_path']} - {img.size}")
        except Exception as e:
            corrupted_images.append(row['image_path'])
    
    if corrupted_images:
        logger.warning(f"Found {len(corrupted_images)} corrupted images")
    else:
        logger.info("Sample images look good ✓")
    
    return len(df), len(missing_images), len(corrupted_images)


def main():
    parser = argparse.ArgumentParser(description='Prepare car condition dataset for training')
    parser.add_argument('--mode', choices=['folders', 'annotations', 'roboflow'], 
                       required=True, help='Dataset preparation mode')
    parser.add_argument('--data-dir', required=True, help='Path to dataset directory')
    parser.add_argument('--output-csv', required=True, help='Output CSV file path')
    parser.add_argument('--annotations-file', help='Path to existing annotations file')
    parser.add_argument('--validate', action='store_true', help='Validate the prepared dataset')
    
    args = parser.parse_args()
    
    logger.info(f"Preparing dataset in mode: {args.mode}")
    
    if args.mode == 'folders':
        df = prepare_dataset_from_folders(args.data_dir, args.output_csv)
    elif args.mode == 'annotations':
        if not args.annotations_file:
            raise ValueError("--annotations-file required for 'annotations' mode")
        df = prepare_dataset_from_annotations(args.annotations_file, args.data_dir, args.output_csv)
    elif args.mode == 'roboflow':
        df = prepare_roboflow_dataset(args.data_dir, args.output_csv)
    
    if args.validate:
        validate_dataset(args.output_csv, args.data_dir)
    
    logger.info(f"Dataset preparation complete! CSV saved to: {args.output_csv}")
    
    # Show example training command
    logger.info("\nTo start training, run:")
    logger.info(f"uv run python scripts/train_model.py --data-csv {args.output_csv} --data-dir {args.data_dir}")


if __name__ == '__main__':
    main()
