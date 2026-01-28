"""
Test trained model on new images.
"""

import torch
import argparse
from PIL import Image
import os
import json
import sys
from pathlib import Path

# Добавляем корневую директорию в path
sys.path.append(str(Path(__file__).parent.parent))

from models.car_classifier import CarConditionClassifier, CarConditionPredictor

# Импортируем улучшенную модель
try:
    from scripts.train_improved_model import ImprovedCarConditionClassifier
except ImportError:
    ImprovedCarConditionClassifier = None

# Импортируем модель с эвристикой
try:
    from scripts.train_heuristic_model import HeuristicCarConditionClassifier
except ImportError:
    HeuristicCarConditionClassifier = None

# Импортируем модель rust-as-dirt
try:
    from models.rust_as_dirt_classifier import RustAsDirtClassifier
except ImportError:
    RustAsDirtClassifier = None


def load_trained_model(model_path, device='auto'):
    """Load trained model from checkpoint"""
    
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    
    # Get the actual weights dictionary
    if 'model_state_dict' in checkpoint:
        weights_dict = checkpoint['model_state_dict']
        print("Found model_state_dict wrapper")
    else:
        weights_dict = checkpoint
        print("Direct weights (no wrapper)")
    
    # Determine model architecture from weights
    has_efficientnet = any('backbone._conv_stem.' in key for key in weights_dict.keys())
    has_resnet = any('backbone.layer1.' in key for key in weights_dict.keys())
    has_rust_as_dirt = any('classifier.' in key and 'cleanliness_classifier' not in key for key in weights_dict.keys())
    
    print(f"Architecture detection:")
    print(f"  EfficientNet: {has_efficientnet}")
    print(f"  ResNet: {has_resnet}")  
    print(f"  RustAsDirt (4-class): {has_rust_as_dirt}")
    
    # Check for RustAsDirtClassifier first (4-class model)
    if has_rust_as_dirt and has_efficientnet and RustAsDirtClassifier is not None:
        print("Loading with RustAsDirtClassifier (4-class EfficientNet)")
        model = RustAsDirtClassifier(num_classes=4, dropout_rate=0.5)
    # Check layer sizes to determine the exact architecture
    elif 'cleanliness_classifier.4.weight' in weights_dict:
        cleanliness_4_key = 'cleanliness_classifier.4.weight'
        layer_size = weights_dict[cleanliness_4_key].shape[0]
        print(f"Cleanliness classifier layer 4 size: {layer_size}")
        
        if layer_size == 256:
            print("Loading with HeuristicCarConditionClassifier (256 hidden units)")
            if HeuristicCarConditionClassifier is None:
                raise ImportError("HeuristicCarConditionClassifier not available")
            model = HeuristicCarConditionClassifier(dropout_rate=0.5)
        elif layer_size == 512:
            print("Loading with ImprovedCarConditionClassifier (512 hidden units)")
            if ImprovedCarConditionClassifier is None:
                raise ImportError("ImprovedCarConditionClassifier not available")
            model = ImprovedCarConditionClassifier(dropout_rate=0.6)
        else:
            print(f"Unknown layer size {layer_size}, trying CarConditionClassifier")
            model = CarConditionClassifier()
    elif has_resnet:
        print("Loading with CarConditionClassifier (ResNet)")
        model = CarConditionClassifier()
    else:
        print("Unknown architecture, trying CarConditionClassifier")
        model = CarConditionClassifier()
    
    # Load weights
    model.load_state_dict(weights_dict)
    model.to(device)
    model.eval()
    
    return model, device


def test_single_image(model_path, image_path, device='auto'):
    """Test model on a single image"""
    
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load model directly
    model, device = load_trained_model(model_path, device)
    
    # Load and process image
    from torchvision import transforms
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Make prediction
    with torch.no_grad():
        # Check if this is RustAsDirtClassifier
        if isinstance(model, RustAsDirtClassifier):
            # 4-class prediction
            predictions = model.predict_condition(image_tensor)
            pred_result = predictions[0]  # Get result for first (only) image
            
            result = {
                'image': os.path.basename(image_path),
                'cleanliness': {
                    'prediction': pred_result['cleanliness'],
                    'confidence': pred_result['confidence']
                },
                'damage': {
                    'prediction': pred_result['damage_status'],
                    'confidence': pred_result['confidence']
                },
                'raw_prediction': pred_result['raw_prediction'],
                'class_probabilities': pred_result['class_probabilities']
            }
        else:
            # Original 2-classifier prediction
            cleanliness_pred, damage_pred = model(image_tensor)
            
            # Get probabilities
            cleanliness_probs = torch.softmax(cleanliness_pred, dim=1)
            damage_probs = torch.softmax(damage_pred, dim=1)
            
            # Get predictions
            clean_prob = cleanliness_probs[0][1].item()  # Probability of being clean
            intact_prob = damage_probs[0][1].item()    # Probability of being intact
            
            cleanliness = 'clean' if clean_prob > 0.5 else 'dirty'
            damage = 'intact' if intact_prob > 0.5 else 'damaged'
            
            result = {
                'image': os.path.basename(image_path),
                'cleanliness': {
                    'prediction': cleanliness,
                    'confidence': clean_prob if cleanliness == 'clean' else 1 - clean_prob
                },
                'damage': {
                    'prediction': damage,
                    'confidence': intact_prob if damage == 'intact' else 1 - intact_prob
                }
            }
        
        print(f"Image: {result['image']}")
        print(f"Cleanliness: {result['cleanliness']['prediction']} ({result['cleanliness']['confidence']:.3f})")
        print(f"Damage: {result['damage']['prediction']} ({result['damage']['confidence']:.3f})")
        
        # Print additional info for RustAsDirtClassifier
        if 'raw_prediction' in result:
            print(f"Raw prediction: {result['raw_prediction']}")
            print("Class probabilities:")
            for class_name, prob in result['class_probabilities'].items():
                print(f"  {class_name}: {prob:.3f}")
        
        return result


def test_batch_images(model_path, images_dir, output_file=None, device='auto'):
    """Test model on a batch of images"""
    
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load model directly
    model, device = load_trained_model(model_path, device)
    
    # Setup transforms
    from torchvision import transforms
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    results = []
    
    # Get all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    image_files = [f for f in os.listdir(images_dir) 
                   if os.path.splitext(f.lower())[1] in image_extensions]
    
    print(f"Testing {len(image_files)} images...")
    
    for img_file in image_files:
        img_path = os.path.join(images_dir, img_file)
        
        try:
            # Load and process image
            image = Image.open(img_path).convert('RGB')
            image_tensor = transform(image).unsqueeze(0).to(device)
            
            # Make prediction
            with torch.no_grad():
                # Check if this is RustAsDirtClassifier
                if isinstance(model, RustAsDirtClassifier):
                    # 4-class prediction
                    predictions = model.predict_condition(image_tensor)
                    pred_result = predictions[0]  # Get result for first (only) image
                    
                    result = {
                        'image_file': img_file,
                        'cleanliness': {
                            'prediction': pred_result['cleanliness'],
                            'confidence': pred_result['confidence']
                        },
                        'damage': {
                            'prediction': pred_result['damage_status'],
                            'confidence': pred_result['confidence']
                        },
                        'raw_prediction': pred_result['raw_prediction'],
                        'class_probabilities': pred_result['class_probabilities']
                    }
                else:
                    # Original 2-classifier prediction
                    cleanliness_pred, damage_pred = model(image_tensor)
                    
                    # Get probabilities
                    cleanliness_probs = torch.softmax(cleanliness_pred, dim=1)
                    damage_probs = torch.softmax(damage_pred, dim=1)
                    
                    # Get predictions
                    clean_prob = cleanliness_probs[0][1].item()  # Probability of being clean
                    intact_prob = damage_probs[0][1].item()    # Probability of being intact
                    
                    cleanliness = 'clean' if clean_prob > 0.5 else 'dirty'
                    damage = 'intact' if intact_prob > 0.5 else 'damaged'
                    
                    result = {
                        'image_file': img_file,
                        'cleanliness': {
                            'prediction': cleanliness,
                            'confidence': clean_prob if cleanliness == 'clean' else 1 - clean_prob
                        },
                        'damage': {
                            'prediction': damage,
                            'confidence': intact_prob if damage == 'intact' else 1 - intact_prob
                        }
                    }
                
                results.append(result)
                
                print(f"{img_file}: Clean={result['cleanliness']['prediction']} "
                      f"({result['cleanliness']['confidence']:.3f}), "
                      f"Damage={result['damage']['prediction']} "
                      f"({result['damage']['confidence']:.3f})")
            
        except Exception as e:
            print(f"Error processing {img_file}: {e}")
    
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_file}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Test trained car condition model')
    parser.add_argument('--model-path', required=True, help='Path to trained model checkpoint')
    parser.add_argument('--image', help='Path to single image to test')
    parser.add_argument('--images-dir', help='Directory containing images to test')
    parser.add_argument('--output', help='Output JSON file for batch results')
    parser.add_argument('--device', default='auto', help='Device to use (auto, cpu, cuda)')
    
    args = parser.parse_args()
    
    if not args.image and not args.images_dir:
        raise ValueError("Either --image or --images-dir must be specified")
    
    print(f"Loading model from: {args.model_path}")
    
    if args.image:
        # Test single image
        result = test_single_image(args.model_path, args.image, args.device)
    
    if args.images_dir:
        # Test batch of images
        results = test_batch_images(args.model_path, args.images_dir, 
                                   args.output, args.device)
        
        # Print summary statistics
        if results:
            clean_count = sum(1 for r in results if r['cleanliness']['prediction'] == 'clean')
            damaged_count = sum(1 for r in results if r['damage']['prediction'] == 'damaged')
            
            print(f"\nSummary:")
            print(f"Total images: {len(results)}")
            print(f"Clean cars: {clean_count} ({100*clean_count/len(results):.1f}%)")
            print(f"Dirty cars: {len(results)-clean_count} ({100*(len(results)-clean_count)/len(results):.1f}%)")
            print(f"Intact cars: {len(results)-damaged_count} ({100*(len(results)-damaged_count)/len(results):.1f}%)")
            print(f"Damaged cars: {damaged_count} ({100*damaged_count/len(results):.1f}%)")


if __name__ == '__main__':
    main()
