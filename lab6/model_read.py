import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# Настройки
MODEL_PATH = 'dogs_cnn_model.keras'
CLASS_NAMES_PATH = 'class_names.txt'
IMG_SIZE = 160

# Загрузка
print(f"Загрузка модели из {MODEL_PATH}...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Модель успешно загружена.")

with open(CLASS_NAMES_PATH, 'r', encoding='utf-8') as f:
    class_names = [line.strip() for line in f if line.strip()]
print(f"Загружено классов: {len(class_names)}")
print(f"Список классов: {class_names}\n")


# Функция классификации
def classify_image(img_path):
    # Загрузка и изменение размера
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)

    img_array = tf.expand_dims(img_array, axis=0)

    # Предсказание
    predictions = model.predict(img_array, verbose=0)
    probabilities = predictions[0]

    # Поиск лучшего класса
    predicted_idx = int(np.argmax(probabilities))
    confidence = 100.0 * float(probabilities[predicted_idx])

    # Вывод результата
    print("-" * 50)
    print(f"Файл:                {img_path}")
    print(f"Предсказанная порода: {class_names[predicted_idx]}")
    print(f"Уверенность:         {confidence:.2f}%")

    # Топ-3 предсказания
    top3_idx = np.argsort(probabilities)[-3:][::-1]
    print("\nТоп-3 предсказания:")
    for rank, idx in enumerate(top3_idx, start=1):
        print(f"  {rank}. {class_names[idx]:<30} — {100.0 * probabilities[idx]:.2f}%")
    print("-" * 50)

    return class_names[predicted_idx], confidence


# Точка входа
if __name__ == "__main__":
    if len(sys.argv) > 1:
        test_path = sys.argv[1]
    else:
        test_path = input("Введите путь к изображению: ").strip().strip('"').strip("'")

    classify_image(test_path)