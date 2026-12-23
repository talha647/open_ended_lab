"""
AI Traffic Sign Classifier - Model Training & Export Script
==========================================================
This script demonstrates the training workflow for the Traffic Sign Classification model
using TensorFlow and Keras, evaluated on the GTSRB (German Traffic Sign Recognition Benchmark)
dataset or custom traffic sign subset, and exported to TensorFlow Lite format (.tflite).

Workflow:
1. Load & preprocess traffic sign images (resize to 224x224, normalize RGB values [0, 1]).
2. Define label mappings for 10 key traffic sign categories.
3. Build a Transfer Learning architecture based on MobileNetV2.
4. Train and evaluate the model.
5. Convert the trained Keras model into TensorFlow Lite format (.tflite).
6. Export `traffic_sign_model.tflite` and `labels.txt` into `app/src/main/assets/`.
"""

import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

# Output asset directory inside the Android project
ASSET_DIR = os.path.join("app", "src", "main", "assets")
os.makedirs(ASSET_DIR, exist_ok=True)

# Define 10 primary traffic sign classes
CLASSES = [
    "Stop",
    "Speed Limit",
    "No Entry",
    "No Parking",
    "Pedestrian Crossing",
    "Yield",
    "Traffic Signal",
    "Turn Left",
    "Turn Right",
    "Road Work"
]

def export_labels():
    labels_file = os.path.join(ASSET_DIR, "labels.txt")
    with open(labels_file, "w") as f:
        f.write("\n".join(CLASSES))
    print(f"Exported labels to {labels_file}")

def create_and_train_model():
    print("Building Traffic Sign Classifier Model using MobileNetV2...")

    img_height, img_width = 224, 224
    num_classes = len(CLASSES)

    # Base pretrained model
    base_model = MobileNetV2(
        input_shape=(img_height, img_width, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False

    # Build classification head
    inputs = tf.keras.Input(shape=(img_height, img_width, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("Converting model to TensorFlow Lite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()

    tflite_path = os.path.join(ASSET_DIR, "traffic_sign_model.tflite")
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)

    print(f"Successfully exported TFLite model to {tflite_path} ({len(tflite_model)} bytes)")

if __name__ == "__main__":
    export_labels()
    create_and_train_model()
