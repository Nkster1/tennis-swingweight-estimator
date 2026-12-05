import torch
from torch import nn
from typing import Type, Optional, List


def _make_dense_block(
    in_features: int, out_features: int, activation_fn: Optional[Type[nn.Module]] = None
) -> nn.Sequential:
    """Build a dense block with Linear -> LayerNorm -> optional activation."""
    layers: List[nn.Module] = [
        nn.Linear(in_features, out_features),
        nn.LayerNorm(out_features),
    ]
    if activation_fn is not None:
        layers.append(activation_fn())

    return nn.Sequential(*layers)


class ResidualBlock(nn.Module):
    """Residual block with bottleneck architecture."""

    def __init__(
        self, input_dim: int, hidden_dim: int, activation_fn: Type[nn.Module] = nn.PReLU
    ):
        super().__init__()
        self.block = nn.Sequential(
            _make_dense_block(input_dim, hidden_dim, activation_fn),
            _make_dense_block(hidden_dim, input_dim, None),
        )
        self.final_activation = activation_fn()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.block(x)
        out += residual
        return self.final_activation(out)


class Discriminator(nn.Module):
    """Fully connected discriminator network."""

    def __init__(
        self,
        input_length: int,
        hidden_dim: int = 100,
        num_blocks: int = 3,
        activation_fn: Type[nn.Module] = nn.PReLU,
        use_logits: bool = True,
    ):
        """Initialize discriminator.

        Args:
            input_length: Input vector dimension
            hidden_dim: Hidden layer size
            num_blocks: Number of hidden blocks
            activation_fn: Activation function class
            use_logits: Output logits (True) or probabilities (False)
        """
        super().__init__()

        layers: List[nn.Module] = []

        layers.append(_make_dense_block(input_length, hidden_dim, activation_fn))

        for _ in range(num_blocks):
            layers.append(_make_dense_block(hidden_dim, hidden_dim, activation_fn))

        layers.append(nn.Linear(hidden_dim, 1))

        if not use_logits:
            layers.append(nn.Sigmoid())

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class ResidualDiscriminator(nn.Module):
    """Discriminator using residual blocks."""

    def __init__(
        self,
        input_length: int,
        hidden_dim: int = 100,
        num_blocks: int = 3,
        activation_fn: Type[nn.Module] = nn.PReLU,
        use_logits: bool = True,
    ):
        """Initialize residual discriminator.

        Args:
            input_length: Input vector dimension
            hidden_dim: Hidden layer size
            num_blocks: Number of residual blocks
            activation_fn: Activation function class
            use_logits: Output logits (True) or probabilities (False)
        """
        super().__init__()

        layers: List[nn.Module] = []

        layers.append(_make_dense_block(input_length, hidden_dim, activation_fn))

        for _ in range(num_blocks):
            layers.append(ResidualBlock(hidden_dim, hidden_dim, activation_fn))
            layers.append(nn.LayerNorm(hidden_dim))

        layers.append(nn.Linear(hidden_dim, 1))

        if not use_logits:
            layers.append(nn.Sigmoid())

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class Generator(nn.Module):
    """Fully connected generator network."""

    def __init__(
        self,
        input_length: int,
        hidden_dim: int = 100,
        num_blocks: int = 3,
        activation_fn: Type[nn.Module] = nn.PReLU,
    ):
        super().__init__()

        layers: List[nn.Module] = []

        layers.append(_make_dense_block(input_length, hidden_dim, activation_fn))

        for _ in range(num_blocks):
            layers.append(_make_dense_block(hidden_dim, hidden_dim, activation_fn))

        layers.append(nn.Linear(hidden_dim, input_length))

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class ResidualGenerator(nn.Module):
    """Generator using residual blocks."""

    def __init__(
        self,
        input_length: int,
        hidden_dim: int = 100,
        num_blocks: int = 2,
        activation_fn: Type[nn.Module] = nn.PReLU,
    ):
        super().__init__()

        layers: List[nn.Module] = []

        layers.append(_make_dense_block(input_length, hidden_dim, activation_fn))
        layers.append(_make_dense_block(hidden_dim, hidden_dim, activation_fn))

        for _ in range(num_blocks):
            layers.append(ResidualBlock(hidden_dim, hidden_dim, activation_fn))
            layers.append(nn.LayerNorm(hidden_dim))

        layers.append(nn.Linear(hidden_dim, input_length))

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class TransformerResidualBlock(nn.Module):
    """
    A drop-in replacement for ResidualBlock that uses Multi-Head Attention.
    It reshapes the flat hidden vector into a sequence to allow self-attention.
    """
    def __init__(
        self, 
        hidden_dim: int, 
        num_heads: int = 4, 
        dropout: float = 0.1,
        activation_fn: Type[nn.Module] = nn.PReLU
    ):
        super().__init__()
        
        # 1. Architectural Constraint: 
        # We need to reshape hidden_dim into (seq_len, embed_dim).
        # To make this robust, we define an internal embedding dimension 
        # that hidden_dim is projected to.
        self.seq_len = 8 # Hyperparameter: How many 'chunks' we break the vector into
        self.embed_dim = 32 # Hyperparameter: The size of each chunk
        self.projection_dim = self.seq_len * self.embed_dim
        
        # Project input to a size compatible with our chosen sequence geometry
        self.input_proj = nn.Linear(hidden_dim, self.projection_dim)
        
        # 2. The Multi-Head Attention
        # Note: batch_first=True makes input (Batch, Seq, Feature)
        self.mha = nn.MultiheadAttention(
            embed_dim=self.embed_dim, 
            num_heads=num_heads, 
            batch_first=True,
            dropout=dropout
        )
        
        self.norm1 = nn.LayerNorm(self.embed_dim)
        
        # 3. Feed Forward Network (The standard transformer MLP part)
        self.ffn = nn.Sequential(
            nn.Linear(self.embed_dim, 2 * self.embed_dim),
            activation_fn(),
            nn.Linear(2 * self.embed_dim, self.embed_dim)
        )
        self.norm2 = nn.LayerNorm(self.embed_dim)
        
        # 4. Project back to original hidden_dim
        self.output_proj = nn.Linear(self.projection_dim, hidden_dim)
        self.final_activation = activation_fn()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (Batch, hidden_dim)
        residual_global = x
        
        # 1. Project and Reshape to Sequence
        # (Batch, hidden_dim) -> (Batch, seq_len * embed_dim) -> (Batch, seq_len, embed_dim)
        x_seq = self.input_proj(x).view(-1, self.seq_len, self.embed_dim)
        
        # 2. Self-Attention with Residual
        attn_out, _ = self.mha(x_seq, x_seq, x_seq)
        x_seq = self.norm1(x_seq + attn_out)
        
        # 3. Feed Forward with Residual
        ffn_out = self.ffn(x_seq)
        x_seq = self.norm2(x_seq + ffn_out)
        
        # 4. Flatten and Project back
        # (Batch, seq_len, embed_dim) -> (Batch, seq_len * embed_dim)
        x_flat = x_seq.view(-1, self.projection_dim)
        out = self.output_proj(x_flat)
        
        # Global Residual connection
        out = out + residual_global
        
        return self.final_activation(out)

class TransformerGenerator(nn.Module):
    def __init__(
        self,
        input_length: int,
        hidden_dim: int = 128, # Slightly larger to accommodate splitting heads
        num_blocks: int = 4,
        activation_fn: Type[nn.Module] = nn.PReLU,
    ):
        super().__init__()

        layers: List[nn.Module] = []

        # Initial projection from Latent -> Hidden
        layers.append(_make_dense_block(input_length, hidden_dim, activation_fn))

        # Add Transformer Blocks instead of simple Residual Blocks
        for _ in range(num_blocks):
            layers.append(
                TransformerResidualBlock(
                    hidden_dim=hidden_dim, 
                    num_heads=8, # Ensure hidden_dim is not too small for this
                    activation_fn=activation_fn
                )
            )

        # Final projection to data dimension
        layers.append(nn.Linear(hidden_dim, input_length))

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

class TransformerDiscriminator(nn.Module):
    def __init__(
        self,
        input_length: int,
        hidden_dim: int = 128,
        num_blocks: int = 4,
        activation_fn: Type[nn.Module] = nn.PReLU,
        use_logits: bool = True,
    ):
        super().__init__()

        layers: List[nn.Module] = []

        # Project Data -> Hidden
        layers.append(_make_dense_block(input_length, hidden_dim, activation_fn))

        # Transformer refinement
        for _ in range(num_blocks):
            layers.append(
                TransformerResidualBlock(
                    hidden_dim=hidden_dim, 
                    num_heads=8,
                    activation_fn=activation_fn
                )
            )

        # Final classification
        layers.append(nn.Linear(hidden_dim, 1))

        if not use_logits:
            layers.append(nn.Sigmoid())

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)