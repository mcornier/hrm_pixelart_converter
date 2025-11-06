"""
Simple test script to verify the HRM Pixel Art Converter implementation
"""

import torch
from models import HRMPixelArtConverter
from config import AutoencoderConfig, HRMConfig
from utils.device_utils import get_device

def test_autoencoder():
    """Test autoencoder forward pass."""
    print("\n" + "="*60)
    print("Testing Autoencoder...")
    print("="*60)

    config = AutoencoderConfig()
    from models.autoencoder import PatchAutoencoder

    model = PatchAutoencoder(config)
    model.eval()

    # Create dummy input (batch of patches with overlap)
    batch_size = 4
    x = torch.randn(batch_size, 3, 20, 20)
    pos = torch.randint(0, 16, (batch_size, 2)).float()

    print(f"Input shape: {x.shape}")
    print(f"Position shape: {pos.shape}")

    # Forward pass
    with torch.no_grad():
        reconstructed, features = model(x, pos)

    print(f"Features shape: {features.shape} (expected: ({batch_size}, 800))")
    print(f"Reconstructed shape: {reconstructed.shape} (expected: ({batch_size}, 3, 16, 16))")

    assert features.shape == (batch_size, 800), "Feature shape mismatch!"
    assert reconstructed.shape == (batch_size, 3, 16, 16), "Reconstructed shape mismatch!"

    print("✓ Autoencoder test passed!")

def test_hrm():
    """Test HRM forward pass."""
    print("\n" + "="*60)
    print("Testing HRM...")
    print("="*60)

    config = HRMConfig()
    from models.hrm import HierarchicalReasoningModel

    model = HierarchicalReasoningModel(config)
    model.eval()

    # Create dummy input sequence
    batch_size = 2
    seq_len = 16  # Number of patches
    x = torch.randn(batch_size, seq_len, 800)

    print(f"Input shape: {x.shape}")

    # Forward pass
    with torch.no_grad():
        output = model(x, N=2, T=2)

    print(f"Output shape: {output.shape} (expected: ({batch_size}, {seq_len}, 800))")

    assert output.shape == (batch_size, seq_len, 800), "Output shape mismatch!"

    print("✓ HRM test passed!")

def test_full_model():
    """Test full HRM Pixel Art Converter."""
    print("\n" + "="*60)
    print("Testing Full Model...")
    print("="*60)

    model = HRMPixelArtConverter(
        ae_config=AutoencoderConfig(),
        hrm_config=HRMConfig()
    )
    model.eval()

    # Create dummy input image
    batch_size = 2
    image_size = 256
    x = torch.randn(batch_size, 3, image_size, image_size)

    print(f"Input image shape: {x.shape}")

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {num_params:,}")

    # Forward pass
    with torch.no_grad():
        output = model(x)

    print(f"Output image shape: {output.shape} (expected: ({batch_size}, 3, {image_size}, {image_size}))")

    assert output.shape == (batch_size, 3, image_size, image_size), "Output shape mismatch!"

    print("✓ Full model test passed!")

    return model

def test_patch_extraction():
    """Test patch extraction and assembly."""
    print("\n" + "="*60)
    print("Testing Patch Extraction/Assembly...")
    print("="*60)

    model = HRMPixelArtConverter(
        ae_config=AutoencoderConfig(),
        hrm_config=HRMConfig()
    )

    # Create test image
    batch_size = 1
    image_size = 256
    image = torch.randn(batch_size, 3, image_size, image_size)

    print(f"Image shape: {image.shape}")

    # Extract patches
    patches, positions, grid_size = model.extract_patches_with_overlap(image)

    print(f"Patches shape: {patches.shape}")
    print(f"Positions shape: {positions.shape}")
    print(f"Grid size: {grid_size}")

    expected_num_patches = (image_size // 16) ** 2
    assert patches.shape[1] == expected_num_patches, f"Expected {expected_num_patches} patches, got {patches.shape[1]}"

    # Create dummy output patches (16x16, no overlap)
    output_patches = torch.randn(batch_size, expected_num_patches, 3, 16, 16)

    # Assemble back
    assembled = model.assemble_patches(output_patches, grid_size)

    print(f"Assembled image shape: {assembled.shape}")

    assert assembled.shape == image.shape, "Assembled image shape mismatch!"

    print("✓ Patch extraction/assembly test passed!")

def test_device_support():
    """Test device support."""
    print("\n" + "="*60)
    print("Testing Device Support...")
    print("="*60)

    # Test device selection
    device = get_device("auto")
    print(f"Selected device: {device}")

    # Create model and move to device
    model = HRMPixelArtConverter()
    model = model.to(device)

    # Create input on device
    x = torch.randn(1, 3, 256, 256, device=device)

    print(f"Input device: {x.device}")

    # Forward pass
    with torch.no_grad():
        output = model(x)

    print(f"Output device: {output.device}")

    assert output.device == device, "Output device mismatch!"

    print("✓ Device support test passed!")

def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("HRM Pixel Art Converter - Model Tests")
    print("="*60)

    try:
        # Test individual components
        test_autoencoder()
        test_hrm()
        test_patch_extraction()

        # Test full model
        model = test_full_model()

        # Test device support
        test_device_support()

        print("\n" + "="*60)
        print("ALL TESTS PASSED! ✓")
        print("="*60)

        print("\nModel is ready for training!")
        print("\nNext steps:")
        print("1. Prepare your dataset (see README.md)")
        print("2. Run training: python train.py --train-path data/train --val-path data/val")
        print("3. Run inference: python inference.py input.png output.png --checkpoint checkpoints/best_model.pt")

    except Exception as e:
        print("\n" + "="*60)
        print(f"TEST FAILED: {e}")
        print("="*60)
        raise

if __name__ == '__main__':
    main()
