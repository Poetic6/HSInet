import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    """
    Vector Quantization module based on CodeFormer's approach.
    This module maps continuous features to discrete codes from a codebook.
    """

    def __init__(self, n_embed, embed_dim, beta=0.25):
        """
        Args:
            n_embed: size of the codebook (number of entries)
            embed_dim: dimension of each codebook entry
            beta: commitment loss weight
        """
        super().__init__()
        self.n_embed = n_embed
        self.embed_dim = embed_dim
        self.beta = beta

        self.embedding = nn.Embedding(n_embed, embed_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_embed, 1.0 / self.n_embed)

    def forward(self, z):
        """
        Args:
            z: input tensor of shape [B, C, H, W]
        Returns:
            quantized: quantized tensor
            codebook_loss: VQ loss
            indices: indices of the codebook entries
        """
        # Reshape z -> (batch, height, width, channel) and flatten
        z = z.permute(0, 2, 3, 1).contiguous()
        z_flattened = z.view(-1, self.embed_dim)

        # Compute L2 distance between z_flattened and embedding weights
        d = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding.weight ** 2, dim=1) - \
            2 * torch.matmul(z_flattened, self.embedding.weight.t())

        # Find nearest codebook entries
        min_encoding_indices = torch.argmin(d, dim=1)

        # Get the encoding one-hot
        min_encodings = torch.zeros(min_encoding_indices.shape[0], self.n_embed).to(z.device)
        min_encodings.scatter_(1, min_encoding_indices.unsqueeze(1), 1)

        # Quantize the latents
        z_q = torch.matmul(min_encodings, self.embedding.weight).view(z.shape)

        # Compute loss for embedding
        codebook_loss = F.mse_loss(z_q, z.detach()) + self.beta * F.mse_loss(z, z_q.detach())

        # Preserve gradients
        z_q = z + (z_q - z).detach()

        # Reshape back to match original input shape
        z_q = z_q.permute(0, 3, 1, 2).contiguous()

        return z_q, codebook_loss, min_encoding_indices.view(z.shape[0], z.shape[1], z.shape[2])


class CodebookLookupTransformer(nn.Module):
    """
    Transformer module that operates on codebook indices for feature refinement
    """

    def __init__(self, dim, num_heads=8, depth=4, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                nn.LayerNorm(dim),
                MultiHeadAttention(dim, num_heads=num_heads, dropout=dropout),
                nn.LayerNorm(dim),
                FeedForward(dim, mlp_ratio, dropout)
            ]))

    def forward(self, x):
        """
        Args:
            x: input tensor of shape [B, C, H, W]
        Returns:
            output: transformed tensor
        """
        # Reshape to sequence format [B, H*W, C]
        b, c, h, w = x.shape
        x = x.permute(0, 2, 3, 1).reshape(b, h * w, c)

        # Apply transformer layers
        for norm1, attn, norm2, ff in self.layers:
            x = x + attn(norm1(x))
            x = x + ff(norm2(x))

        # Reshape back to spatial format [B, C, H, W]
        x = x.reshape(b, h, w, c).permute(0, 3, 1, 2)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        x = (attn @ v).transpose(1, 2).reshape(b, n, c)
        x = self.proj(x)
        x = self.dropout(x)
        return x


class FeedForward(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)
