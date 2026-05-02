# -*- coding: utf-8 -*-
"""
Mammographic (PGM) classifier — 3 classes: benign, malignant, Normal
Improvements: CLAHE preprocessing, augmentation, class weights,
early stopping, LR scheduling, best-model checkpoint.
"""

import os
import json
import random
import numpy as np
import cv2
from collections import Counter

import tensorflow as tf
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from keras.optimizers import Adam
from keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

# -----------------------------
# 0) Reproducibility
# -----------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# -----------------------------
# 1) Paths & Classes
# -----------------------------
base_dir = r"D:\python code\my Multi disease prediction system\dataset_images\mammographic"
classes = ["benign", "malignant", "Normal"]       # <- folder names must match

SAVE_PATH = r"D:\python code\my Multi disease prediction system\static\models\mammo_bc.keras"
LABELS_JSON = r"D:\python code\my Multi disease prediction system\static\models\mammo_labels.json"

# -----------------------------
# 2) Load PGM images with CLAHE
# -----------------------------
img_size = 224
images, labels = [], []

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

for label_idx, cls in enumerate(classes):
    cls_folder = os.path.join(base_dir, cls)
    if not os.path.isdir(cls_folder):
        raise FileNotFoundError(f"Folder not found: {cls_folder}")

    for fname in os.listdir(cls_folder):
        if not fname.lower().endswith(".pgm"):
            continue
        fpath = os.path.join(cls_folder, fname)

        img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        # resize + contrast enhance
        img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
        img = clahe.apply(img)

        images.append(img)
        labels.append(label_idx)

X = np.array(images, dtype=np.float32)
y = np.array(labels, dtype=np.int64)

# scale to [0,1] and add channel dim
X = (X / 255.0)[..., np.newaxis]

print("Dataset loaded:", X.shape, y.shape)
print("Class distribution:", {classes[i]: c for i, c in Counter(y).items()})

# -----------------------------
# 3) Train/Val/Test split
# -----------------------------
# First split: train+val vs test
X_tmp, X_test, y_tmp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=SEED, stratify=y
)
# Second split: train vs val
X_train, X_val, y_train, y_val = train_test_split(
    X_tmp, y_tmp, test_size=0.1765, random_state=SEED, stratify=y_tmp
)  # 0.1765 of 0.85 ~= 0.15 → final 70/15/15 split

print("Splits ->", "Train:", X_train.shape, "Val:", X_val.shape, "Test:", X_test.shape)

# -----------------------------
# 4) Augmentation (on-the-fly)
# -----------------------------
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.08,
    height_shift_range=0.08,
    shear_range=0.08,
    zoom_range=0.12,
    horizontal_flip=True,
    fill_mode='nearest'
)
# IMPORTANT: we already normalized X; no rescale here.
datagen.fit(X_train)

# -----------------------------
# 5) Class weights (handle imbalance)
# -----------------------------
class_weights_arr = compute_class_weight(
    class_weight='balanced', classes=np.unique(y_train), y=y_train
)
class_weights = {i: float(w) for i, w in enumerate(class_weights_arr)}
print("Class weights:", {classes[i]: w for i, w in class_weights.items()})

# -----------------------------
# 6) Model (compact but strong)
# -----------------------------
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(img_size, img_size, 1)),
    BatchNormalization(),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),

    Conv2D(128, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),

    Conv2D(256, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(len(classes), activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# -----------------------------
# 7) Callbacks
# -----------------------------
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=SAVE_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        save_weights_only=False,
        mode='max',
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=7,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
]

# -----------------------------
# 8) Train
# -----------------------------
BATCH = 32
EPOCHS = 50

history = model.fit(
    datagen.flow(X_train, y_train, batch_size=BATCH, shuffle=True),
    steps_per_epoch=max(1, len(X_train) // BATCH),
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

# NOTE: best model already saved by ModelCheckpoint; still save final to same path for safety
model.save(SAVE_PATH)
print(f"Model saved to: {SAVE_PATH}")

# -----------------------------
# 9) Evaluation on Test set
# -----------------------------
print("\nEvaluating on TEST set...")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {test_acc*100:.2f}%")

y_prob = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_prob, axis=1)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=classes, digits=4))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------------
# 10) Save labels map for inference
# -----------------------------
with open(LABELS_JSON, "w", encoding="utf-8") as f:
    json.dump({"index_to_class": {i: c for i, c in enumerate(classes)}}, f, ensure_ascii=False, indent=2)
print(f"Labels map saved to: {LABELS_JSON}")
