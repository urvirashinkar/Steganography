"""
LSB (Least Significant Bit) Encoder for Steganography

This module encodes secret text messages into images by replacing the least
significant bit of each RGB channel with binary data from the message.

Usage:
    python lsb_encoder.py input_image.png "secret message" output_image.png
"""

import sys
from PIL import Image
import numpy as np


# Delimiter to mark end of message (16 bits)
DELIMITER = "1111111111111110"


def text_to_binary(text: str) -> str:
    """
    Convert text string to binary representation.
    Each character is converted to 8-bit binary.

    Args:
        text: The text message to convert

    Returns:
        Binary string representation of the text
    """
    binary = ''.join(format(ord(char), '08b') for char in text)
    return binary


def encode_message(image: Image.Image, message: str) -> Image.Image:
    """
    Encode a secret message into an image using LSB steganography.

    Args:
        image: PIL Image object (will be converted to RGB)
        message: Secret text message to hide

    Returns:
        PIL Image object with encoded message

    Raises:
        ValueError: If message is too long for the image
    """
    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')

    # Get image dimensions
    width, height = image.size
    total_pixels = width * height
    total_bits_available = total_pixels * 3  # 3 channels: R, G, B

    # Prepare the message with delimiter
    binary_message = text_to_binary(message) + DELIMITER
    message_length = len(binary_message)

    # Check if message fits in image
    if message_length > total_bits_available:
        raise ValueError(
            f"Message too long! Image can hold {total_bits_available} bits, "
            f"but message requires {message_length} bits."
        )

    # Convert image to numpy array for efficient manipulation
    img_array = np.array(image)
    pixels = img_array.copy()

    # Encode each bit of the message
    bit_index = 0
    for y in range(height):
        for x in range(width):
            if bit_index >= message_length:
                break

            # Process each channel (R, G, B)
            for channel in range(3):
                if bit_index >= message_length:
                    break

                # Get current pixel value
                pixel_value = pixels[y, x, channel]

                # Clear the LSB and set it to the message bit
                message_bit = int(binary_message[bit_index])
                new_pixel_value = (pixel_value & 0xFE) | message_bit

                pixels[y, x, channel] = new_pixel_value
                bit_index += 1

    # Convert back to PIL Image
    encoded_image = Image.fromarray(pixels, mode='RGB')

    return encoded_image


def encode_image(input_path: str, message: str, output_path: str) -> dict:
    """
    Load an image, encode a message, and save the result.

    Args:
        input_path: Path to input image (PNG or JPG)
        message: Secret text message to hide
        output_path: Path to save the steganographic image

    Returns:
        Dictionary with encoding statistics
    """
    # Load the image
    image = Image.open(input_path)

    # Encode the message
    encoded_image = encode_message(image, message)

    # Save as PNG (lossless compression is important!)
    encoded_image.save(output_path, format='PNG')

    # Calculate statistics
    binary_message = text_to_binary(message) + DELIMITER
    width, height = image.size
    total_capacity = width * height * 3

    return {
        'input_path': input_path,
        'output_path': output_path,
        'message_length': len(message),
        'bits_used': len(binary_message),
        'total_capacity': total_capacity,
        'utilization_percent': round((len(binary_message) / total_capacity) * 100, 2),
        'image_dimensions': (width, height)
    }


def main():
    """Main function for command-line usage."""
    if len(sys.argv) < 4:
        print("Usage: python lsb_encoder.py <input_image> <message> <output_image>")
        print("Example: python lsb_encoder.py photo.png 'Hello World!' encoded.png")
        sys.exit(1)

    input_path = sys.argv[1]
    message = sys.argv[2]
    output_path = sys.argv[3]

    try:
        stats = encode_image(input_path, message, output_path)

        print("\n" + "=" * 50)
        print("  LSB ENCODING SUCCESSFUL")
        print("=" * 50)
        print(f"  Input image:    {stats['input_path']}")
        print(f"  Output image:   {stats['output_path']}")
        print(f"  Dimensions:     {stats['image_dimensions'][0]}x{stats['image_dimensions'][1]} pixels")
        print(f"  Message length: {stats['message_length']} characters")
        print(f"  Bits used:      {stats['bits_used']} bits")
        print(f"  Capacity used:  {stats['utilization_percent']}%")
        print("=" * 50)
        print("\nEncoding complete! The steganographic image is ready.")

    except FileNotFoundError:
        print(f"Error: Input image '{input_path}' not found.")
        sys.exit(1)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
