"""
Dataset Generator for Steganography Detection

This module generates a dataset of clean and steganographic images
for training a machine learning detector. It creates synthetic images
(gradients, solid colors, patterns) to avoid internet dependencies.

Output:
    - dataset/clean/: Original images
    - dataset/stego/: Steganographic images with hidden messages
    - dataset/labels.csv: Labels file (0=clean, 1=stego)

Usage:
    python generate_dataset.py
"""

import os
import random
import csv
import numpy as np
from PIL import Image
from pathlib import Path

# Import the encoder from the same package
from lsb_encoder import encode_message


# Base directory for the dataset
BASE_DIR = Path(__file__).parent / "dataset"
CLEAN_DIR = BASE_DIR / "clean"
STEGO_DIR = BASE_DIR / "stego"
LABELS_FILE = BASE_DIR / "labels.csv"

# Sample Lorem Ipsum messages for hiding
LOREM_MESSAGES = [
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit.",
    "Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua.",
    "Ut enim ad minim veniam, quis nostrud exercitation ullamco.",
    "Duis aute irure dolor in reprehenderit in voluptate velit esse.",
    "Excepteur sint occaecat cupidatat non proident sunt in culpa.",
    "The quick brown fox jumps over the lazy dog.",
    "Pack my box with five dozen liquor jugs.",
    "How vexingly quick daft zebras jump!",
    "Secret message hidden using LSB steganography technique.",
    "This is a confidential message that should not be detected.",
    "Cryptography and steganography go hand in hand.",
    "Information security is paramount in the digital age.",
    "Hidden data can be transmitted without detection.",
    "The art of hiding information is ancient.",
    "Modern steganography uses digital images as cover.",
]


def generate_solid_color_image(width: int, height: int) -> Image.Image:
    """Generate a solid color image with random color."""
    color = (
        random.randint(0, 255),
        random.randint(0, 255),
        random.randint(0, 255)
    )
    return Image.new('RGB', (width, height), color)


def generate_gradient_image(width: int, height: int) -> Image.Image:
    """Generate a horizontal or vertical gradient image."""
    img_array = np.zeros((height, width, 3), dtype=np.uint8)

    # Random gradient direction
    if random.choice([True, False]):
        # Horizontal gradient
        color1 = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        color2 = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))

        for x in range(width):
            ratio = x / width
            r = int(color1[0] * (1 - ratio) + color2[0] * ratio)
            g = int(color1[1] * (1 - ratio) + color2[1] * ratio)
            b = int(color1[2] * (1 - ratio) + color2[2] * ratio)
            img_array[:, x] = [r, g, b]
    else:
        # Vertical gradient
        color1 = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        color2 = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))

        for y in range(height):
            ratio = y / height
            r = int(color1[0] * (1 - ratio) + color2[0] * ratio)
            g = int(color1[1] * (1 - ratio) + color2[1] * ratio)
            b = int(color1[2] * (1 - ratio) + color2[2] * ratio)
            img_array[y, :] = [r, g, b]

    return Image.fromarray(img_array)


def generate_checkerboard_image(width: int, height: int) -> Image.Image:
    """Generate a checkerboard pattern image."""
    img_array = np.zeros((height, width, 3), dtype=np.uint8)

    # Random colors for checkerboard
    color1 = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
    color2 = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))

    # Random square size
    square_size = random.randint(10, 50)

    for y in range(height):
        for x in range(width):
            if ((x // square_size) + (y // square_size)) % 2 == 0:
                img_array[y, x] = color1
            else:
                img_array[y, x] = color2

    return Image.fromarray(img_array)


def generate_noise_image(width: int, height: int) -> Image.Image:
    """Generate an image with random noise."""
    img_array = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
    return Image.fromarray(img_array)


def generate_striped_image(width: int, height: int) -> Image.Image:
    """Generate an image with horizontal or vertical stripes."""
    img_array = np.zeros((height, width, 3), dtype=np.uint8)

    color1 = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
    color2 = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))

    stripe_width = random.randint(5, 30)

    if random.choice([True, False]):
        # Horizontal stripes
        for y in range(height):
            if (y // stripe_width) % 2 == 0:
                img_array[y, :] = color1
            else:
                img_array[y, :] = color2
    else:
        # Vertical stripes
        for x in range(width):
            if (x // stripe_width) % 2 == 0:
                img_array[:, x] = color1
            else:
                img_array[:, x] = color2

    return Image.fromarray(img_array)


def generate_radial_image(width: int, height: int) -> Image.Image:
    """Generate a radial gradient image."""
    img_array = np.zeros((height, width, 3), dtype=np.uint8)

    center_x, center_y = width // 2, height // 2
    max_radius = min(width, height) // 2

    color1 = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
    color2 = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))

    for y in range(height):
        for x in range(width):
            distance = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
            ratio = min(distance / max_radius, 1.0)
            r = int(color1[0] * (1 - ratio) + color2[0] * ratio)
            g = int(color1[1] * (1 - ratio) + color2[1] * ratio)
            b = int(color1[2] * (1 - ratio) + color2[2] * ratio)
            img_array[y, x] = [r, g, b]

    return Image.fromarray(img_array)


def generate_synthetic_image(img_type: str = None) -> Image.Image:
    """
    Generate a synthetic image of a random or specified type.

    Args:
        img_type: Type of image to generate, or None for random

    Returns:
        PIL Image object
    """
    # Common image sizes
    sizes = [(256, 256), (512, 512), (400, 300), (640, 480), (800, 600)]
    width, height = random.choice(sizes)

    if img_type is None:
        img_type = random.choice([
            'solid', 'gradient', 'checkerboard', 'noise', 'striped', 'radial'
        ])

    generators = {
        'solid': generate_solid_color_image,
        'gradient': generate_gradient_image,
        'checkerboard': generate_checkerboard_image,
        'noise': generate_noise_image,
        'striped': generate_striped_image,
        'radial': generate_radial_image,
    }

    return generators[img_type](width, height)


def generate_dataset(num_images: int = 200) -> dict:
    """
    Generate a dataset of clean and steganographic images.

    Args:
        num_images: Number of image pairs to generate

    Returns:
        Dictionary with generation statistics
    """
    # Create directories
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    STEGO_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\nGenerating dataset with {num_images} image pairs...")
    print(f"  Clean images: {CLEAN_DIR}")
    print(f"  Stego images: {STEGO_DIR}")
    print()

    labels = []
    generated_types = {}

    for i in range(num_images):
        # Generate a random synthetic image
        img_type = random.choice([
            'solid', 'gradient', 'checkerboard', 'noise', 'striped', 'radial'
        ])
        generated_types[img_type] = generated_types.get(img_type, 0) + 1

        # Generate clean image
        clean_image = generate_synthetic_image(img_type)
        clean_filename = f"img_{i:04d}.png"
        clean_path = CLEAN_DIR / clean_filename
        clean_image.save(clean_path, format='PNG')

        # Select a random message to hide
        message = random.choice(LOREM_MESSAGES)

        # Create stego version
        try:
            stego_image = encode_message(clean_image, message)
            stego_filename = f"img_{i:04d}.png"
            stego_path = STEGO_DIR / stego_filename
            stego_image.save(stego_path, format='PNG')

            # Add labels
            labels.append((clean_filename, 0))  # 0 = clean
            labels.append((stego_filename, 1))  # 1 = stego

            # Progress indicator
            if (i + 1) % 20 == 0:
                print(f"  Generated {i + 1}/{num_images} image pairs...")

        except ValueError as e:
            print(f"  Warning: Skipping image {i} - {e}")

    # Write labels to CSV
    with open(LABELS_FILE, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['filename', 'label'])
        writer.writerows(labels)

    stats = {
        'total_images': len(labels),
        'clean_images': sum(1 for _, label in labels if label == 0),
        'stego_images': sum(1 for _, label in labels if label == 1),
        'image_types': generated_types,
        'labels_file': str(LABELS_FILE)
    }

    return stats


def main():
    """Main function."""
    print("=" * 60)
    print("  STEGANOGRAPHY DATASET GENERATOR")
    print("=" * 60)

    try:
        stats = generate_dataset(num_images=200)

        print("\n" + "=" * 60)
        print("  DATASET GENERATION COMPLETE")
        print("=" * 60)
        print(f"  Total images:     {stats['total_images']}")
        print(f"  Clean images:     {stats['clean_images']}")
        print(f"  Stego images:     {stats['stego_images']}")
        print(f"  Labels file:      {stats['labels_file']}")
        print("\n  Image types generated:")
        for img_type, count in stats['image_types'].items():
            print(f"    - {img_type}: {count}")
        print("=" * 60)
        print("\nDataset ready for training!")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)


if __name__ == "__main__":
    main()
