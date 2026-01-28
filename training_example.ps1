# Пример команд для обучения модели на датасете с царапинами и ржавчиной

# 1. Подготовка датасета (если у вас есть папки с изображениями)
uv run python scripts/prepare_dataset.py `
  --mode folders `
  --data-dir "D:/datasets/car_condition" `
  --output-csv "car_dataset.csv" `
  --validate

# 2. Обучение модели 
uv run python scripts/train_model.py `
  --data-csv "car_dataset.csv" `
  --data-dir "D:/datasets/car_condition" `
  --output-dir "./trained_models" `
  --epochs 50 `
  --batch-size 32 `
  --lr 0.001 `
  --test-size 0.2 `
  --val-size 0.2

# 3. Тестирование обученной модели
uv run python scripts/test_model.py `
  --model-path "./trained_models/best_model.pth" `
  --images-dir "D:/test_images" `
  --output "test_results.json"

# 4. Запуск API с обученной моделью
$env:MODEL_PATH="./trained_models/best_model.pth"
uv run python main.py
