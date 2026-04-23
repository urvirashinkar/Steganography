"""
ML Detector Trainer for Steganography Detection

This module trains a Random Forest classifier to detect steganographic images
based on statistical features extracted from the image data.

Features extracted:
    - LSB plane statistics (mean, variance for R, G, B channels)
    - Chi-square score for LSB distribution analysis
    - Adjacent pixel difference histogram statistics
    - Noise level estimate using Laplacian variance

Output:
    - detector_model.pkl: Trained model saved with joblib
    - feature_importance.png: Feature importance visualization

Usage:
    python train_detector.py
"""

import os
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.preprocessing import StandardScaler
import joblib
import cv2


# Base directory
BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"
CLEAN_DIR = DATASET_DIR / "clean"
STEGO_DIR = DATASET_DIR / "stego"
LABELS_FILE = DATASET_DIR / "labels.csv"
MODEL_PATH = BASE_DIR / "detector_model.pkl"
FEATURE_IMPORTANCE_PATH = BASE_DIR / "feature_importance.png"


def extract_lsb_statistics(image_array: np.ndarray) -> list:
    """
    Extract LSB (Least Significant Bit) plane statistics.

    For each RGB channel, compute:
    - Mean of LSB plane
    - Variance of LSB plane

    Args:
        image_array: Numpy array of shape (H, W, 3)

    Returns:
        List of 6 features (mean and variance for each channel)
    """
    features = []

    for channel in range(3):
        # Extract LSB plane
        lsb_plane = image_array[:, :, channel] & 1

        # Calculate statistics
        mean_lsb = np.mean(lsb_plane)
        var_lsb = np.var(lsb_plane)

        features.extend([mean_lsb, var_lsb])

    return features


def extract_chi_square_score(image_array: np.ndarray) -> list:
    """
    Calculate Chi-square score between observed and expected LSB distributions.

    For natural images, LSBs should be roughly 50/50 distributed.
    Steganographic embedding can disturb this distribution.

    Args:
        image_array: Numpy array of shape (H, W, 3)

    Returns:
        List of 3 chi-square scores (one per channel)
    """
    features = []
    height, width = image_array.shape[:2]
    total_pixels = height * width

    for channel in range(3):
        # Extract LSB plane
        lsb_plane = image_array[:, :, channel] & 1

        # Count 0s and 1s
        count_0 = np.sum(lsb_plane == 0)
        count_1 = np.sum(lsb_plane == 1)

        # Expected values (50/50 distribution)
        expected = total_pixels / 2

        # Chi-square calculation
        if expected > 0:
            chi_square = ((count_0 - expected) ** 2 / expected) + \
                         ((count_1 - expected) ** 2 / expected)
        else:
            chi_square = 0

        features.append(chi_square)

    return features


def extract_pixel_difference_histogram(image_array: np.ndarray) -> list:
    """
    Extract histogram statistics of pixel value differences between adjacent pixels.

    Steganographic embedding tends to increase high-frequency components,
    which can be detected through pixel difference analysis.

    Args:
        image_array: Numpy array of shape (H, W, 3)

    Returns:
        List of 6 features (mean and std of horizontal and vertical differences)
    """
    features = []

    # Convert to grayscale for difference calculation
    if len(image_array.shape) == 3:
        gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    else:
        gray = image_array

    # Horizontal differences
    horizontal_diff = np.diff(gray, axis=1)
    features.append(np.mean(np.abs(horizontal_diff)))
    features.append(np.std(horizontal_diff))

    # Vertical differences
    vertical_diff = np.diff(gray, axis=0)
    features.append(np.mean(np.abs(vertical_diff)))
    features.append(np.std(vertical_diff))

    return features


def extract_laplacian_variance(image_array: np.ndarray) -> list:
    """
    Estimate noise level using Laplacian variance.

    Steganographic embedding introduces high-frequency noise,
    which increases the Laplacian variance.

    Args:
        image_array: Numpy array of shape (H, W, 3)

    Returns:
        List with 1 feature (Laplacian variance)
    """
    # Convert to grayscale
    if len(image_array.shape) == 3:
        gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    else:
        gray = image_array

    # Apply Laplacian operator
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)

    # Calculate variance
    laplacian_variance = np.var(laplacian)

    return [laplacian_variance]


def extract_features(image_path: Path) -> np.ndarray:
    """
    Extract all features from an image.

    Args:
        image_path: Path to the image file

    Returns:
        Numpy array of shape (14,) containing all features
    """
    # Load image
    image = Image.open(image_path)
    if image.mode != 'RGB':
        image = image.convert('RGB')

    # Convert to numpy array
    image_array = np.array(image)

    # Extract all feature sets
    features = []

    # 1. LSB statistics (6 features)
    features.extend(extract_lsb_statistics(image_array))

    # 2. Chi-square scores (3 features)
    features.extend(extract_chi_square_score(image_array))

    # 3. Pixel difference histogram (4 features)
    features.extend(extract_pixel_difference_histogram(image_array))

    # 4. Laplacian variance (1 feature)
    features.extend(extract_laplacian_variance(image_array))

    return np.array(features)


def load_dataset() -> tuple:
    """
    Load the dataset and extract features for all images.

    Returns:
        Tuple of (features_array, labels_array, image_paths)
    """
    print("\nLoading dataset...")

    # Read labels - use (filename, directory) as key to handle duplicate filenames
    labels_dict = {}
    with open(LABELS_FILE, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = row['filename']
            label = int(row['label'])
            # Store all entries with same filename (we'll match by directory later)
            if filename not in labels_dict:
                labels_dict[filename] = {'clean': None, 'stego': None}
            # Determine which directory this entry belongs to based on label
            # We need to track both clean and stego separately
            labels_dict[filename]['label'] = label  # This will be overwritten, but that's ok

    # Build labels by reading the CSV in order and matching to directories
    # Clean images are listed first in CSV for each pair, stego second
    clean_labels = {}
    stego_labels = {}

    with open(LABELS_FILE, 'r') as f:
        reader = csv.DictReader(f)
        prev_filename = None
        for row in reader:
            filename = row['filename']
            label = int(row['label'])
            if label == 0:
                clean_labels[filename] = 0
            else:
                stego_labels[filename] = 1

    # Collect all image paths
    image_paths = []
    for img_file in os.listdir(CLEAN_DIR):
        if img_file.endswith('.png'):
            image_paths.append((CLEAN_DIR / img_file, img_file, 0))

    for img_file in os.listdir(STEGO_DIR):
        if img_file.endswith('.png'):
            image_paths.append((STEGO_DIR / img_file, img_file, 1))

    print(f"  Found {len(image_paths)} images")

    # Extract features for each image
    features_list = []
    labels_list = []
    valid_paths = []

    for img_path, img_name, expected_label in image_paths:
        try:
            features = extract_features(img_path)
            # Use the directory-based label (clean dir = 0, stego dir = 1)
            label = expected_label

            features_list.append(features)
            labels_list.append(label)
            valid_paths.append(img_name)

        except Exception as e:
            print(f"  Warning: Could not process {img_name}: {e}")

    return np.array(features_list), np.array(labels_list), valid_paths


def train_detector() -> dict:
    """
    Train the Random Forest detector model.

    Returns:
        Dictionary with training statistics and metrics
    """
    # Load dataset
    X, y, image_paths = load_dataset()

    if len(X) == 0:
        raise ValueError("No images found in dataset. Run generate_dataset.py first.")

    print(f"\nExtracted features for {len(X)} images")
    print(f"  Clean images: {sum(y == 0)}")
    print(f"  Stego images: {sum(y == 1)}")

    # Split dataset
    X_train, X_test, y_train, y_test, paths_train, paths_test = train_test_split(
        X, y, image_paths, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"\nTraining set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")

    # Train Random Forest classifier
    print("\nTraining Random Forest classifier...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train_scaled, y_train)

    # Evaluate on test set
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)

    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'classification_report': classification_report(y_test, y_pred, target_names=['Clean', 'Stego']),
    }

    # Feature names for importance
    feature_names = [
        'LSB_R_mean', 'LSB_R_var',
        'LSB_G_mean', 'LSB_G_var',
        'LSB_B_mean', 'LSB_B_var',
        'Chi2_R', 'Chi2_G', 'Chi2_B',
        'H_Diff_mean', 'H_Diff_std',
        'V_Diff_mean', 'V_Diff_std',
        'Laplacian_var'
    ]

    # Save model and scaler
    joblib.dump((model, scaler), MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")

    # Plot feature importance
    plot_feature_importance(model.feature_importances_, feature_names)
    print(f"Feature importance plot saved to: {FEATURE_IMPORTANCE_PATH}")

    return {
        'model': model,
        'scaler': scaler,
        'metrics': metrics,
        'feature_names': feature_names,
        'feature_importances': model.feature_importances_,
        'X_test': X_test_scaled,
        'y_test': y_test,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }


def plot_feature_importance(importances: np.ndarray, feature_names: list):
    """
    Create and save a feature importance bar chart.

    Args:
        importances: Array of feature importance values
        feature_names: List of feature names
    """
    # Sort by importance
    sorted_idx = np.argsort(importances)[::-1]

    plt.figure(figsize=(12, 8))
    plt.barh(range(len(importances)), importances[sorted_idx], align='center')
    plt.yticks(range(len(importances)), [feature_names[i] for i in sorted_idx])
    plt.xlabel('Feature Importance')
    plt.ylabel('Feature')
    plt.title('Feature Importance for Steganography Detection')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(FEATURE_IMPORTANCE_PATH, dpi=150, bbox_inches='tight')
    plt.close()


def print_metrics(metrics: dict):
    """Print evaluation metrics in a formatted way."""
    print("\n" + "=" * 60)
    print("  MODEL EVALUATION METRICS")
    print("=" * 60)
    print(f"  Accuracy:           {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"  Precision:          {metrics['precision']:.4f}")
    print(f"  Recall:             {metrics['recall']:.4f}")
    print(f"  F1-Score:           {metrics['f1_score']:.4f}")
    print("\n  Confusion Matrix:")
    print(f"  {metrics['confusion_matrix']}")
    print("\n  Classification Report:")
    print(metrics['classification_report'])
    print("=" * 60)


def main():
    """Main function."""
    print("=" * 60)
    print("  STEGANOGRAPHY DETECTOR TRAINER")
    print("=" * 60)

    # Check if dataset exists
    if not LABELS_FILE.exists():
        print("\nError: Dataset not found!")
        print("Please run 'python generate_dataset.py' first to create the dataset.")
        exit(1)

    try:
        results = train_detector()
        print_metrics(results['metrics'])

        print("\nTraining complete! The detector model is ready to use.")
        print("Use app.py to test the detector with the Streamlit interface.")

    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
        exit(1)


if __name__ == "__main__":
    main()
