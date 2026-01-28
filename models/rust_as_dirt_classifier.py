import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from efficientnet_pytorch import EfficientNet

class RustAsDirtClassifier(nn.Module):
    """
    Neural network for car condition assessment where:
    - Rust is treated as dirt (clean/dirty classification)
    - Scratches and dents are treated as damage (intact/damaged classification)
    
    This approach solves the dirt detection problem by leveraging rust dataset
    as a proxy for dirtiness.
    """
    
    def __init__(self, num_classes=4, dropout_rate=0.5):
        super(RustAsDirtClassifier, self).__init__()
        
        # Use EfficientNet-B3 as backbone for best performance
        self.backbone = EfficientNet.from_pretrained('efficientnet-b3')
        
        # Get the number of features from EfficientNet
        num_features = self.backbone._fc.in_features
        
        # Remove the original classifier
        self.backbone._fc = nn.Identity()
        
        # Add custom classifier layers
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(256, num_classes)
        )
        
        # Class mapping for interpretation
        self.class_names = ['clean_intact', 'clean_damaged', 'dirty_intact', 'dirty_damaged']
    
    def forward(self, x):
        # Extract features using EfficientNet backbone
        features = self.backbone(x)
        
        # Classify into 4 categories
        output = self.classifier(features)
        
        return output
    
    def predict_condition(self, x):
        """
        Predict car condition and return interpretable results
        """
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = F.softmax(logits, dim=1)
            predicted_classes = torch.argmax(probabilities, dim=1)
            
            results = []
            for i in range(x.size(0)):
                pred_class = predicted_classes[i].item()
                confidence = probabilities[i][pred_class].item()
                
                # Interpret the prediction
                class_name = self.class_names[pred_class]
                
                # Determine cleanliness and damage status
                is_dirty = 'dirty' in class_name
                is_damaged = 'damaged' in class_name
                
                result = {
                    'cleanliness': 'dirty' if is_dirty else 'clean',
                    'damage_status': 'damaged' if is_damaged else 'intact',
                    'confidence': confidence,
                    'raw_prediction': class_name,
                    'class_probabilities': {
                        name: probabilities[i][j].item() 
                        for j, name in enumerate(self.class_names)
                    }
                }
                results.append(result)
            
            return results
    
    def get_separate_predictions(self, x):
        """
        Get separate predictions for cleanliness and damage
        """
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = F.softmax(logits, dim=1)
            
            # Calculate aggregate probabilities
            # Clean = clean_intact + clean_damaged
            clean_prob = probabilities[:, 0] + probabilities[:, 1]
            dirty_prob = probabilities[:, 2] + probabilities[:, 3]
            
            # Intact = clean_intact + dirty_intact
            intact_prob = probabilities[:, 0] + probabilities[:, 2]
            damaged_prob = probabilities[:, 1] + probabilities[:, 3]
            
            return {
                'cleanliness': {
                    'clean': clean_prob,
                    'dirty': dirty_prob
                },
                'damage': {
                    'intact': intact_prob,
                    'damaged': damaged_prob
                }
            }

def create_rust_as_dirt_model(num_classes=4, dropout_rate=0.5):
    """Factory function to create the model"""
    return RustAsDirtClassifier(num_classes=num_classes, dropout_rate=dropout_rate)

if __name__ == "__main__":
    # Test model creation
    model = create_rust_as_dirt_model()
    print(f"Model created successfully!")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Test forward pass
    test_input = torch.randn(2, 3, 224, 224)
    output = model(test_input)
    print(f"Output shape: {output.shape}")
    
    # Test prediction method
    results = model.predict_condition(test_input)
    for i, result in enumerate(results):
        print(f"Sample {i+1}: {result}")
