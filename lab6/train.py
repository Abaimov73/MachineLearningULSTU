import pathlib
import shutil
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# Путь к набору данных
source_dir = pathlib.Path('stanford_dogs_data/Images')
subset_dir = pathlib.Path('stanford_dogs_data/Images_10')

if not source_dir.exists():
    raise FileNotFoundError(f"Папка не найдена: {source_dir.resolve()}")

# Из 120 классов берутся первые 10
all_subdirs = sorted([d for d in source_dir.iterdir() if d.is_dir()])
selected = all_subdirs[:10]  # 10 классов

print("Выбранные классы:")
for d in selected:
    print("  ", d.name)

if not subset_dir.exists():
    print(f"\nСоздаю папку {subset_dir} и копирую изображения...")
    subset_dir.mkdir(parents=True, exist_ok=True)
    for d in selected:
        target = subset_dir / d.name
        if not target.exists():
            shutil.copytree(d, target)
    print("Готово.")
else:
    print(f"\nПапка {subset_dir} уже существует, используем её.")

# Набор данных
IMG_SIZE = 160
BATCH_SIZE = 32

train_ds = tf.keras.utils.image_dataset_from_directory(
    subset_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    subset_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
num_classes = len(class_names)
print(f"\nКлассов: {num_classes}")
print(f"Список: {class_names}")

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# Модель
model = models.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.Rescaling(1./255),

    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),

    # Блок 1
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.3),

    # Блок 2
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.3),

    # Блок 3
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.3),

    # Голова
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation='softmax')
])

model.summary()

# Компиляция
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

early_stop = callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=5,
    restore_best_weights=True
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=1e-6
)

# Обучение
EPOCHS = 40
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stop, reduce_lr]
)

# Сохранение
MODEL_PATH = 'dogs_cnn_model.keras'
model.save(MODEL_PATH)
print(f"\nМодель сохранена: {MODEL_PATH}")

with open('class_names.txt', 'w', encoding='utf-8') as f:
    for name in class_names:
        f.write(name + '\n')
print("Список классов сохранён: class_names.txt")