import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Image settings
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10

# Dataset paths
train_dir = r"E:\\brain_tumer_ml\\Combined Dataset\\train"
test_dir = r"E:\\brain_tumer_ml\\Combined Dataset\\test"

# Check if paths exist
print("Training path exists:", os.path.exists(train_dir))
print("Testing path exists:", os.path.exists(test_dir))

if not os.path.exists(train_dir):
    print("Training folder not found. Please check path.")
    exit()

if not os.path.exists(test_dir):
    print("Testing folder not found. Please check path.")
    exit()

# Data preprocessing + augmentation
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)

# Load training data
train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

# Load testing data
test_data = test_datagen.flow_from_directory(
    test_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

# CNN Model
model = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(224, 224, 3)),

    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

    tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(4, activation="softmax")  # 4 classes
])

# Compile model
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Model summary
model.summary()

# Train model
history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=EPOCHS
)

# Save model
model.save("brain_tumor_model.keras")

print("\nModel training completed successfully!")
print("Saved as: brain_tumor_model.keras")