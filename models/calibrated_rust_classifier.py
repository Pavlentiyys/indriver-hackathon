#!/usr/bin/env python3
"""
Улучшенная версия RustAsDirtClassifier с настраиваемыми порогами
"""

import torch
import torch.nn.functional as F
from models.rust_as_dirt_classifier import RustAsDirtClassifier

class CalibratedRustAsDirtClassifier(RustAsDirtClassifier):
    """
    Калиброванная версия RustAsDirtClassifier с настраиваемыми порогами
    для более реалистичных предсказаний
    """
    
    def __init__(self, num_classes=4, dropout_rate=0.5, 
                 dirty_threshold=0.3, damage_threshold=0.6):
        super().__init__(num_classes, dropout_rate)
        
        # Пороги для принятия решений
        self.dirty_threshold = dirty_threshold    # Порог для определения грязи
        self.damage_threshold = damage_threshold  # Порог для определения повреждений
        
    def predict_condition_calibrated(self, x):
        """
        Предсказание с калиброванными порогами
        """
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = F.softmax(logits, dim=1)
            
            results = []
            for i in range(x.size(0)):
                # Агрегированные вероятности
                clean_prob = probabilities[i][0] + probabilities[i][1]  # clean_intact + clean_damaged
                dirty_prob = probabilities[i][2] + probabilities[i][3]  # dirty_intact + dirty_damaged
                
                intact_prob = probabilities[i][0] + probabilities[i][2]  # clean_intact + dirty_intact
                damaged_prob = probabilities[i][1] + probabilities[i][3]  # clean_damaged + dirty_damaged
                
                # Применяем пороги
                is_dirty = dirty_prob > self.dirty_threshold
                is_damaged = damaged_prob > self.damage_threshold
                
                # Определяем финальную классификацию
                if is_dirty and is_damaged:
                    final_class = 'dirty_damaged'
                    final_prob = probabilities[i][3].item()
                elif is_dirty and not is_damaged:
                    final_class = 'dirty_intact'
                    final_prob = probabilities[i][2].item()
                elif not is_dirty and is_damaged:
                    final_class = 'clean_damaged'
                    final_prob = probabilities[i][1].item()
                else:
                    final_class = 'clean_intact'
                    final_prob = probabilities[i][0].item()
                
                result = {
                    'cleanliness': 'dirty' if is_dirty else 'clean',
                    'damage_status': 'damaged' if is_damaged else 'intact',
                    'confidence': float(max(clean_prob, dirty_prob, intact_prob, damaged_prob)),
                    'raw_prediction': final_class,
                    'class_probabilities': {
                        name: probabilities[i][j].item() 
                        for j, name in enumerate(self.class_names)
                    },
                    'aggregated_probabilities': {
                        'clean': float(clean_prob),
                        'dirty': float(dirty_prob),
                        'intact': float(intact_prob),
                        'damaged': float(damaged_prob)
                    },
                    'thresholds_applied': {
                        'dirty_threshold': self.dirty_threshold,
                        'damage_threshold': self.damage_threshold,
                        'dirty_exceeded': bool(is_dirty),
                        'damage_exceeded': bool(is_damaged)
                    }
                }
                results.append(result)
            
            return results

def create_calibrated_model(model_path, dirty_threshold=0.3, damage_threshold=0.6):
    """
    Создает калиброванную модель с настроенными порогами
    """
    import torch
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    checkpoint = torch.load(model_path, map_location=device)
    
    model = CalibratedRustAsDirtClassifier(
        num_classes=4, 
        dropout_rate=0.5,
        dirty_threshold=dirty_threshold,
        damage_threshold=damage_threshold
    )
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    return model

if __name__ == "__main__":
    # Тест калиброванной модели
    model_path = "./trained_models_rust_as_dirt/best_model.pth"
    
    # Создаем модель с более строгими порогами
    model = create_calibrated_model(
        model_path, 
        dirty_threshold=0.4,    # Более высокий порог для грязи
        damage_threshold=0.7    # Более высокий порог для повреждений
    )
    
    print("Калиброванная модель создана!")
    print(f"Dirty threshold: {model.dirty_threshold}")
    print(f"Damage threshold: {model.damage_threshold}")
