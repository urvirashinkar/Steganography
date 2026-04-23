"""
LSB (Least Significant Bit) Decoder for Steganography

This module extracts hidden text messages from steganographic images
by reading the least significant bit of each RGB channel.

Usage:
    python lsb_decoder.py stego_image.png
"""

import sys
from PIL import Image
import numpy as np


# Delimiter to mark end of message (16 bits)
DELIMITER = "1111111111111110"


def binary_to_text(binary: str) -> str:
    """
    Convert binary string back to text.
    Every 8 bits are converted to one character.

    Args:
        binary: Binary string representation

    Returns:
        Decoded text string
    """
    text = ''
    # Process 8 bits at a time
    for i in range(0, len(binary), 8):
        byte = binary[i:i+8]
        if len(byte) == 8:
            char_code = int(byte, 2)
            # Only add printable characters
            if 32 <= char_code <= 126 or char_code in (9, 10, 13):
                text += chr(char_code)
    return text


def decode_message(image: Image.Image) -> str:
    """
    Decode a hidden message from a steganographic image.

    Args:
        image: PIL Image object containing hidden message

    Returns:
        Extracted secret message

    Raises:
        ValueError: If no valid message is found
    """
    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')

    # Convert to numpy array
    img_array = np.array(image)
    height, width = img_array.shape[:2]

    # Extract LSBs from all channels
    binary_data = ''
    for y in range(height):
        for x in range(width):
            for channel in range(3):
                # Extract LSB (least significant bit)
                lsb = img_array[y, x, channel] & 1
                binary_data += str(lsb)

                # Check if we've found the delimiter
                if len(binary_data) >= 16 and binary_data[-16:] == DELIMITER:
                    # Remove delimiter and convert to text
                    message_binary = binary_data[:-16]
                    return binary_to_text(message_binary)

    # If we reach here, no delimiter was found
    raise ValueError(
        "No valid message found! The image may not contain a hidden message, "
        "or the delimiter was not detected. Make sure the image was encoded "
        "using the LSB encoder with the correct delimiter."
    )


def decode_image(image_path: str) -> dict:
    """
    Load a steganographic image and extract the hidden message.

    Args:
        image_path: Path to the steganographic image

    Returns:
        Dictionary with decoding results
    """
    # Load the image
    image = Image.open(image_path)
    width, height = image.size

    # Decode the message
    message = decode_message(image)

    return {
        'image_path': image_path,
        'message': message,
        'message_length': len(message),
        'image_dimensions': (width, height)
    }


def main():
    """Main function for command-line usage."""
    if len(sys.argv) < 2:
        print("Usage: python lsb_decoder.py <stego_image>")
        print("Example: python lsb_decoder.py encoded.png")
        sys.exit(1)

    image_path = sys.argv[1]

    try:
        result = decode_image(image_path)

        print("\n" + "=" * 50)
        print("  LSB DECODING SUCCESSFUL")
        print("=" * 50)
        print(f"  Image:          {result['image_path']}")
        print(f"  Dimensions:     {result['image_dimensions'][0]}x{result['image_dimensions'][1]} pixels")
        print(f"  Message length: {result['message_length']} characters")
        print("-" * 50)
        print("  EXTRACTED MESSAGE:")
        print("-" * 50)
        print(f"  {result['message']}")
        print("=" * 50)

    except FileNotFoundError:
        print(f"Error: Image '{image_path}' not found.")
        sys.exit(1)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
