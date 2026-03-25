import os

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    MaxPooling2D,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# --- 1. CONFIGURATION ---
train_dir = r"D:\new_fer2013\train"
test_dir = r"D:\new_fer2013\test"
img_width, img_height = 48, 48
batch_size = 64  # Increased slightly for stability

# --- 2. DATA AUGMENTATION (CRITICAL FIX) ---
# This creates new "fake" images by tilting/zooming, preventing overfitting
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,  # Rotate image slightly
    width_shift_range=0.1,  # Shift left/right
    height_shift_range=0.1,  # Shift up/down
    shear_range=0.1,  # Shear transformation
    zoom_range=0.1,  # Zoom in/out
    horizontal_flip=True,  # Flip image
    fill_mode="nearest",
)

# Test data should NOT be augmented (only rescaled)
test_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_width, img_height),
    color_mode="grayscale",
    batch_size=batch_size,
    class_mode="categorical",
    shuffle=True,
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(img_width, img_height),
    color_mode="grayscale",
    batch_size=batch_size,
    class_mode="categorical",
    shuffle=False,
)

# --- 3. BUILD DEEPER MODEL (Mini-VGG Style) ---
model = Sequential()

# Block 1
model.add(
    Conv2D(
        32,
        (3, 3),
        padding="same",
        activation="relu",
        input_shape=(img_width, img_height, 1),
    )
)
model.add(BatchNormalization())
model.add(Conv2D(64, (3, 3), padding="same", activation="relu"))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

# Block 2 (Deeper features)
model.add(Conv2D(128, (3, 3), padding="same", activation="relu"))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Conv2D(128, (3, 3), padding="same", activation="relu"))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

# Block 3
model.add(Flatten())
model.add(Dense(512, activation="relu"))
model.add(BatchNormalization())
model.add(Dropout(0.5))

# Output Layer
model.add(Dense(train_generator.num_classes, activation="softmax"))

# --- 4. OPTIMIZER & CALLBACKS ---
# Adam with a specific learning rate is often more stable
opt = Adam(learning_rate=0.001)

# Callbacks are essential to get that last 5-10% accuracy
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "emotion_model.h5",
    monitor="val_accuracy",
    verbose=1,
    save_best_only=True,
    mode="max",
)

# If accuracy gets stuck, lower the learning rate
reduce_lr = ReduceLROnPlateau(
    monitor="val_loss", factor=0.2, patience=5, verbose=1, min_lr=0.00001
)

model.compile(optimizer=opt, loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

# --- 5. TRAIN ---
epochs = 50
history = model.fit(
    train_generator,
    epochs=epochs,
    validation_data=test_generator,
    callbacks=[checkpoint, reduce_lr],
)

print("Training finished. Better model saved as 'emotion_model.h5'")
