"""
Configuration for HRM Pixel Art Converter
Based on the HRM paper (arxiv:2506.21734v3)
"""

# Patch configuration
PATCH_SIZE = 16  # Output patch size
PATCH_OVERLAP_SIZE = 20  # Input patch size with overlap
OVERLAP_MARGIN = (PATCH_OVERLAP_SIZE - PATCH_SIZE) // 2  # 2 pixels on each side

# Autoencoder configuration
class AutoencoderConfig:
    # CNN encoder: 20x20x3 -> 10x10x16 -> 8x8x12
    input_channels = 3  # RGB
    input_size = PATCH_OVERLAP_SIZE  # 20x20

    # First conv layer output
    conv1_out_channels = 16
    conv1_out_size = 10  # 10x10

    # Second conv layer output (before cropping)
    conv2_out_channels = 12
    conv2_out_size = 10  # Still 10x10, we'll crop to 8x8

    # Final feature size after cropping
    feature_spatial_size = 8  # 8x8
    feature_channels = 12
    feature_dim = feature_spatial_size * feature_spatial_size * feature_channels  # 768

    # Position embedding dimension
    pos_embed_dim = 32  # For X, Y position (16 each)

    # Total patch embedding dimension for HRM
    patch_embed_dim = feature_dim + pos_embed_dim  # 768 + 32 = 800

    # Decoder output
    output_size = PATCH_SIZE  # 16x16
    output_channels = 3  # RGB

# HRM configuration (based on paper)
class HRMConfig:
    # Patch embedding dimension
    d_model = AutoencoderConfig.patch_embed_dim  # 800

    # Low-level and High-level modules
    num_layers_low = 12  # LF module layers
    num_layers_high = 12  # HF module layers

    # Attention heads
    num_heads = 8

    # MLP ratio
    mlp_ratio = 2
    d_ff = d_model * mlp_ratio  # 1600

    # Dropout
    dropout = 0.1

    # Recurrent dynamics
    T = 2  # Low-level timesteps per high-level cycle
    N = 2  # High-level cycles per forward pass

    # Adaptive Computation Time (ACT)
    use_act = True
    M_max = 8  # Maximum number of segments
    M_min_sample_prob = 0.1  # Probability of sampling M_min from [2, M_max]

# Training configuration
class TrainingConfig:
    batch_size = 16
    learning_rate = 1e-4
    weight_decay = 0.01
    num_epochs = 100

    # Deep supervision
    use_deep_supervision = True

    # Device selection
    device = "auto"  # "cpu", "cuda", "directml", or "auto"

    # Checkpointing
    save_every_n_epochs = 10
    checkpoint_dir = "checkpoints"

    # Logging
    log_every_n_steps = 100

# Data configuration
class DataConfig:
    # Dataset paths (to be set by user)
    train_data_path = "data/train"
    val_data_path = "data/val"

    # Image preprocessing
    image_size = 256  # Images will be resized to this size

    # Data augmentation
    use_augmentation = True
    flip_horizontal = True
    flip_vertical = False
    rotation_degrees = [0, 90, 180, 270]
