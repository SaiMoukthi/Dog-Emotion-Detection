"""
Dog Emotion Classifier - Training Script
==========================================
Trains a 4-class dog emotion classifier (happy, sad, angry, relaxed) using
transfer learning on top of MobileNetV2 (pretrained on ImageNet).

Usage:
    python training/train.py

Expects data laid out as:
    dataset/train/<class_name>/*.jpg
    dataset/test/<class_name>/*.jpg   (held-out test set, used for final eval)

Outputs:
    models/dog_emotion_model.keras   - final trained model
    models/class_indices.json        - class name <-> index mapping
    results/training_history.png     - accuracy/loss curves
    results/confusion_matrix.png     - confusion matrix on test set
    results/classification_report.txt
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42
CLASS_NAMES = ["angry", "happy", "relaxed", "sad"]  # alphabetical, matches Keras default

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "train")
TEST_DIR = os.path.join(BASE_DIR, "dataset", "test")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

HEAD_EPOCHS = 10
FINE_TUNE_EPOCHS = 6
FINE_TUNE_AT = 120  # unfreeze layers from this index onward in the base model


def build_datasets():
    """Loads train/val (90/10 split of dataset/train) and test datasets."""
    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        validation_split=0.1,
        subset="training",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        validation_split=0.1,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        shuffle=False,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
    )

    class_names = train_ds.class_names
    print(f"Detected classes: {class_names}")

    # Preprocess (MobileNetV2 expects inputs scaled to [-1, 1])
    def prep(x, y):
        return preprocess_input(x), y

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(prep, num_parallel_calls=autotune).cache().prefetch(autotune)
    val_ds = val_ds.map(prep, num_parallel_calls=autotune).cache().prefetch(autotune)
    test_ds_raw = test_ds  # keep raw (un-prefetched, ordered) for confusion matrix labels
    test_ds = test_ds.map(prep, num_parallel_calls=autotune).cache().prefetch(autotune)

    return train_ds, val_ds, test_ds, test_ds_raw, class_names


def build_model(num_classes):
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ], name="augmentation")

    # Load MobileNetV2 with ImageNet weights. We build with weights=None and load
    # a locally-bundled weights file (training/pretrained_weights/) because some
    # sandboxed/offline environments block the default storage.googleapis.com
    # download URL used by tf.keras.applications. If you have internet access,
    # you can just pass weights="imagenet" instead.
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights=None,
    )
    weights_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "pretrained_weights",
        "mobilenetv2_1.0_128_no_top.h5",
    )
    if os.path.exists(weights_path):
        base_model.load_weights(weights_path)
        print(f"Loaded pretrained ImageNet weights from {weights_path}")
    else:
        print("WARNING: pretrained weights file not found, training from scratch!")
    base_model.trainable = False

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = data_augmentation(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    return model, base_model


def plot_history(hist1, hist2, save_path):
    acc = hist1.history["accuracy"] + hist2.history["accuracy"]
    val_acc = hist1.history["val_accuracy"] + hist2.history["val_accuracy"]
    loss = hist1.history["loss"] + hist2.history["loss"]
    val_loss = hist1.history["val_loss"] + hist2.history["val_loss"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(acc, label="train")
    axes[0].plot(val_acc, label="val")
    axes[0].axvline(len(hist1.history["accuracy"]) - 0.5, color="gray", linestyle="--", label="fine-tune start")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(loss, label="train")
    axes[1].plot(val_loss, label="val")
    axes[1].axvline(len(hist1.history["loss"]) - 0.5, color="gray", linestyle="--", label="fine-tune start")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm, class_names, save_path):
    fig, ax = plt.subplots(figsize=(6, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (test set)")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    train_ds, val_ds, test_ds, test_ds_raw, class_names = build_datasets()
    num_classes = len(class_names)

    model, base_model = build_model(num_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
    ]

    print("\n=== Phase 1: training classifier head (base frozen) ===")
    history1 = model.fit(train_ds, validation_data=val_ds, epochs=HEAD_EPOCHS, callbacks=callbacks)

    print("\n=== Phase 2: fine-tuning top layers of MobileNetV2 ===")
    base_model.trainable = True
    for layer in base_model.layers[:FINE_TUNE_AT]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=HEAD_EPOCHS + FINE_TUNE_EPOCHS,
        initial_epoch=history1.epoch[-1] + 1,
        callbacks=callbacks,
    )

    # --- Save model + class mapping ---
    model_path = os.path.join(MODEL_DIR, "dog_emotion_model.keras")
    model.save(model_path)
    with open(os.path.join(MODEL_DIR, "class_indices.json"), "w") as f:
        json.dump({i: name for i, name in enumerate(class_names)}, f, indent=2)
    print(f"\nSaved model to {model_path}")

    # --- Evaluate on held-out test set ---
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"\nFinal TEST accuracy: {test_acc:.4f}  |  TEST loss: {test_loss:.4f}")

    y_true = np.concatenate([y.numpy() for _, y in test_ds_raw], axis=0).argmax(axis=1)
    y_pred_probs = model.predict(test_ds)
    y_pred = y_pred_probs.argmax(axis=1)

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report)
    with open(os.path.join(RESULTS_DIR, "classification_report.txt"), "w") as f:
        f.write(f"Test accuracy: {test_acc:.4f}\nTest loss: {test_loss:.4f}\n\n")
        f.write(report)

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_names, os.path.join(RESULTS_DIR, "confusion_matrix.png"))
    plot_history(history1, history2, os.path.join(RESULTS_DIR, "training_history.png"))

    print("\nAll artifacts saved to models/ and results/")


if __name__ == "__main__":
    main()
