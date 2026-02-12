"""
=============================================================================
Partie A : Deep Learning – Segmentation sémantique de l'eau avec U-Net
=============================================================================
Ce script :
  1. Charge et prétraite le dataset RIWA v2 (images + masques binaires).
  2. Construit une architecture U-Net classique (encodeur / décodeur).
  3. Entraîne le modèle et sauvegarde les poids dans "water_unet_model.keras".
  4. Évalue le modèle sur le jeu de validation.

Technologies : Python, TensorFlow / Keras, OpenCV, NumPy, Matplotlib
=============================================================================
"""

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "riwa_v2")
TRAIN_IMG_DIR = os.path.join(BASE_DIR, "images")
TRAIN_MASK_DIR = os.path.join(BASE_DIR, "masks")
VAL_IMG_DIR = os.path.join(BASE_DIR, "validation", "images")
VAL_MASK_DIR = os.path.join(BASE_DIR, "validation", "masks")

IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 32
EPOCHS = 10
MODEL_SAVE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "water_unet_model.keras")

# ---------------------------------------------------------------------------
# 2. Chargement et prétraitement des données
# ---------------------------------------------------------------------------

def load_dataset(img_dir: str, mask_dir: str):
    """Charge les images et masques depuis les répertoires indiqués."""
    images, masks = [], []
    filenames = sorted(os.listdir(img_dir))
    print(f"[INFO] Chargement de {len(filenames)} images depuis {img_dir} …")

    for fname in filenames:
        # --- Image ---
        img_path = os.path.join(img_dir, fname)
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
        img = img.astype(np.float32) / 255.0  # normalisation [0, 1]

        # --- Masque (binaire : 0 ou 1) ---
        mask_fname = os.path.splitext(fname)[0] + ".png"
        mask_path = os.path.join(mask_dir, mask_fname)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        mask = cv2.resize(mask, (IMG_WIDTH, IMG_HEIGHT))
        mask = (mask > 127).astype(np.float32)  # binarisation
        mask = np.expand_dims(mask, axis=-1)     # (H, W, 1)

        images.append(img)
        masks.append(mask)

    return np.array(images), np.array(masks)


def augment(image, mask):
    """Augmentation simple : flip horizontal aléatoire."""
    if tf.random.uniform(()) > 0.5:
        image = tf.image.flip_left_right(image)
        mask = tf.image.flip_left_right(mask)
    return image, mask


def make_dataset(images, masks, batch_size, augment_data=False):
    """Crée un tf.data.Dataset optimisé."""
    ds = tf.data.Dataset.from_tensor_slices((images, masks))
    if augment_data:
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.shuffle(512).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

# ---------------------------------------------------------------------------
# 3. Architecture U-Net
# ---------------------------------------------------------------------------

def conv_block(x, n_filters):
    """Bloc convolutionnel : 2 × (Conv2D + BatchNorm + ReLU)."""
    x = layers.Conv2D(n_filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(n_filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return x


def encoder_block(x, n_filters):
    """Encodeur : conv_block puis MaxPool (retourne skip + sortie poolée)."""
    skip = conv_block(x, n_filters)
    pool = layers.MaxPooling2D(2)(skip)
    pool = layers.Dropout(0.3)(pool)
    return skip, pool


def decoder_block(x, skip, n_filters):
    """Décodeur : UpConv + concaténation skip + conv_block."""
    x = layers.Conv2DTranspose(n_filters, 2, strides=2, padding="same")(x)
    x = layers.Concatenate()([x, skip])
    x = layers.Dropout(0.3)(x)
    x = conv_block(x, n_filters)
    return x


def build_unet(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)):
    """Construit le modèle U-Net complet."""
    inputs = layers.Input(shape=input_shape)

    # --- Encodeur ---
    s1, p1 = encoder_block(inputs, 32)
    s2, p2 = encoder_block(p1, 64)
    s3, p3 = encoder_block(p2, 128)
    s4, p4 = encoder_block(p3, 256)

    # --- Bottleneck ---
    b = conv_block(p4, 512)

    # --- Décodeur ---
    d1 = decoder_block(b, s4, 256)
    d2 = decoder_block(d1, s3, 128)
    d3 = decoder_block(d2, s2, 64)
    d4 = decoder_block(d3, s1, 32)

    # --- Sortie ---
    outputs = layers.Conv2D(1, 1, padding="same", activation="sigmoid")(d4)

    model = keras.Model(inputs, outputs, name="UNet_Water_Segmentation")
    return model

# ---------------------------------------------------------------------------
# 4. Métriques personnalisées
# ---------------------------------------------------------------------------

def dice_coefficient(y_true, y_pred):
    """Dice coefficient (F1 pour segmentation)."""
    smooth = 1e-6
    y_true_f = tf.cast(tf.reshape(y_true, [-1]), tf.float32)
    y_pred_f = tf.cast(tf.reshape(y_pred, [-1]), tf.float32)
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )


def iou_metric(y_true, y_pred):
    """Intersection over Union (IoU)."""
    smooth = 1e-6
    y_true_f = tf.cast(tf.reshape(y_true, [-1]), tf.float32)
    y_pred_f = tf.cast(tf.reshape(y_pred > 0.5, [-1]), tf.float32)
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)

# ---------------------------------------------------------------------------
# 5. Entraînement
# ---------------------------------------------------------------------------

def plot_training_history(history):
    """Affiche les courbes de loss et de dice coefficient."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history["loss"], label="Train Loss")
    axes[0].plot(history.history["val_loss"], label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["dice_coefficient"], label="Train Dice")
    axes[1].plot(history.history["val_dice_coefficient"], label="Val Dice")
    axes[1].set_title("Dice Coefficient")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=120)
    plt.show()
    print("[INFO] Courbes sauvegardées dans training_curves.png")


def visualize_predictions(model, images, masks, n=4):
    """Affiche quelques prédictions côte à côte."""
    preds = model.predict(images[:n])
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    for i in range(n):
        axes[i, 0].imshow(images[i])
        axes[i, 0].set_title("Image")
        axes[i, 1].imshow(masks[i, :, :, 0], cmap="gray")
        axes[i, 1].set_title("Masque réel")
        axes[i, 2].imshow(preds[i, :, :, 0] > 0.5, cmap="gray")
        axes[i, 2].set_title("Prédiction")
        for ax in axes[i]:
            ax.axis("off")
    plt.tight_layout()
    plt.savefig("predictions_sample.png", dpi=120)
    plt.show()
    print("[INFO] Échantillons sauvegardés dans predictions_sample.png")


def main():
    print("=" * 60)
    print("PARTIE A – Entraînement U-Net pour segmentation de l'eau")
    print("=" * 60)

    # --- Chargement des données ---
    X_train, y_train = load_dataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR)
    X_val, y_val = load_dataset(VAL_IMG_DIR, VAL_MASK_DIR)

    print(f"[INFO] Train : {X_train.shape[0]} images  |  Val : {X_val.shape[0]} images")

    # --- Création des datasets TF ---
    train_ds = make_dataset(X_train, y_train, BATCH_SIZE, augment_data=True)
    val_ds = make_dataset(X_val, y_val, BATCH_SIZE, augment_data=False)

    # --- Construction du modèle ---
    model = build_unet()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy", dice_coefficient, iou_metric],
    )
    model.summary()

    # --- Callbacks ---
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            MODEL_SAVE_PATH, monitor="val_dice_coefficient",
            mode="max", save_best_only=True, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_dice_coefficient", mode="max",
            patience=7, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, verbose=1
        ),
    ]

    # --- Entraînement ---
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    # --- Évaluation ---
    print("\n[INFO] Évaluation sur le jeu de validation :")
    results = model.evaluate(val_ds)
    for name, val in zip(model.metrics_names, results):
        print(f"  {name:25s} : {val:.4f}")

    # --- Visualisation ---
    plot_training_history(history)
    visualize_predictions(model, X_val, y_val)

    print(f"\n[OK] Modèle sauvegardé : {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()
