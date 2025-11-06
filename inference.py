"""
Inference script for HRM Pixel Art Converter
"""

import torch
import argparse
from PIL import Image
from torchvision import transforms
from pathlib import Path

from models import HRMPixelArtConverter
from utils.device_utils import get_device, move_to_device
from config import AutoencoderConfig, HRMConfig


def load_image(image_path, size=256):
    """
    Load and preprocess an image.

    Args:
        image_path: Path to image file
        size: Size to resize to

    Returns:
        image_tensor: (1, 3, H, W) - Preprocessed image tensor
    """
    image = Image.open(image_path).convert('RGB')

    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ])

    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension
    return image_tensor


def save_image(tensor, output_path):
    """
    Save a tensor as an image.

    Args:
        tensor: (1, 3, H, W) or (3, H, W) - Image tensor
        output_path: Path to save image
    """
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)

    # Convert to PIL
    tensor = tensor.clamp(0, 1)
    tensor = tensor.cpu()

    to_pil = transforms.ToPILImage()
    image = to_pil(tensor)

    # Save
    image.save(output_path)
    print(f"Saved output to: {output_path}")


def convert_image(model, image_path, output_path, device, image_size=256):
    """
    Convert an image to pixel art.

    Args:
        model: HRM Pixel Art Converter model
        image_path: Path to input image
        output_path: Path to save output
        device: Device to run on
        image_size: Size to process image at
    """
    # Load image
    print(f"Loading image: {image_path}")
    image_tensor = load_image(image_path, size=image_size)

    # Move to device
    image_tensor = move_to_device(image_tensor, device)

    # Inference
    print("Converting to pixel art...")
    model.eval()
    with torch.no_grad():
        output_tensor = model(image_tensor)

    # Save output
    save_image(output_tensor, output_path)


def main():
    parser = argparse.ArgumentParser(description='Convert image to pixel art using HRM')
    parser.add_argument('input', type=str, help='Input image path')
    parser.add_argument('output', type=str, help='Output image path')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cpu', 'cuda', 'directml'],
                        help='Device to use')
    parser.add_argument('--size', type=int, default=256,
                        help='Image size to process')

    args = parser.parse_args()

    # Get device
    device = get_device(args.device)

    # Create model
    print("Creating model...")
    model = HRMPixelArtConverter(
        ae_config=AutoencoderConfig(),
        hrm_config=HRMConfig()
    )

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    # Move to device
    model = move_to_device(model, device)

    # Convert image
    convert_image(model, args.input, args.output, device, args.size)

    print("Done!")


if __name__ == '__main__':
    main()
