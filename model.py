from layer import *

from codebook import VectorQuantizer, CodebookLookupTransformer

import torch
import torch.nn as nn


class DirectNetWithCodebook(nn.Module):
    def __init__(self, nch_in=189, nch_out=189, nch_ker=64, norm='bnorm', nblk=2,
                 codebook_size=1024, codebook_dim=64, transformer_depth=4, transformer_heads=8):
        super(DirectNetWithCodebook, self).__init__()

        self.nch_in = nch_in
        self.nch_out = nch_out
        self.nch_ker = nch_ker
        self.norm = norm
        self.nblk = nblk
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim

        if norm == 'bnorm':
            self.bias = False
        else:
            self.bias = True

        # Encoder
        self.encoder = CNR2d(self.nch_in, self.nch_ker, kernel_size=3, stride=1, padding=1, padding_mode='reflection',
                             norm=[], relu=0.0)

        # ResBlocks
        resconv = []
        for i in range(self.nblk):
            resconv += [
                ResBlock(self.nch_ker, self.nch_ker, kernel_size=3, stride=1, padding=1, padding_mode='reflection',
                         norm=self.norm, relu=0.0)]
        self.resconv = nn.Sequential(*resconv)

        # Feature projection to codebook dimension
        self.proj_to_codebook = CNR2d(self.nch_ker, self.codebook_dim, kernel_size=1, stride=1, padding=0,
                                      norm=self.norm, relu=0.0)

        # Vector Quantizer (Codebook)
        self.quantize = VectorQuantizer(n_embed=codebook_size, embed_dim=codebook_dim, beta=0.25)

        # Codebook Lookup Transformer
        self.transformer = CodebookLookupTransformer(
            dim=codebook_dim,
            num_heads=transformer_heads,
            depth=transformer_depth,
            mlp_ratio=4.0,
            dropout=0.1
        )

        # Feature projection back to model dimension
        self.proj_from_codebook = CNR2d(self.codebook_dim, self.nch_ker, kernel_size=1, stride=1, padding=0,
                                        norm=self.norm, relu=0.0)

        # Decoder
        self.decoder = CNR2d(self.nch_ker, self.nch_ker, kernel_size=3, stride=1, padding=1, padding_mode='reflection',
                             norm=self.norm, relu=[])

        # Output layer
        self.conv = Conv2d(self.nch_ker, self.nch_out, kernel_size=3, stride=1, padding=1, padding_mode='reflection')

    def forward(self, x):
        # Encode
        x = self.encoder(x)
        x0 = x

        # ResBlocks
        x = self.resconv(x)

        # Project to codebook dimension
        x_proj = self.proj_to_codebook(x)

        # Apply vector quantization
        x_quantized, codebook_loss, _ = self.quantize(x_proj)

        # Apply transformer for codebook lookup refinement
        x_refined = self.transformer(x_quantized)

        # Project back to model dimension
        x = self.proj_from_codebook(x_refined)

        # Decode
        x = self.decoder(x)
        x = x + x0

        # Output
        x = self.conv(x)

        return x, codebook_loss


class DirectNet(nn.Module):
    def __init__(self, nch_in=189, nch_out=189, nch_ker=64, norm='bnorm', nblk=2):
        super(DirectNet, self).__init__()

        self.nch_in = nch_in
        self.nch_out = nch_out
        self.nch_ker = nch_ker
        self.norm = norm
        self.nblk = nblk

        if norm == 'bnorm':
            self.bias = False
        else:
            self.bias = True

        self.encoder = CNR2d(self.nch_in, self.nch_ker, kernel_size=3, stride=1, padding=1, padding_mode='reflection', norm=[], relu=0.0)

        resconv = []
        for i in range(self.nblk):
            resconv += [ResBlock(self.nch_ker, self.nch_ker, kernel_size=3, stride=1, padding=1, padding_mode='reflection', norm=self.norm, relu=0.0)]
        self.resconv = nn.Sequential(*resconv)

        self.decoder = CNR2d(self.nch_ker, self.nch_ker, kernel_size=3, stride=1, padding=1, padding_mode='reflection', norm=self.norm, relu=[])

        self.conv = Conv2d(self.nch_ker, self.nch_out, kernel_size=3, stride=1, padding=1, padding_mode='reflection')

    def forward(self, x):
        x = self.encoder(x)
        x0 = x

        x = self.resconv(x)

        x = self.decoder(x)
        x = x + x0

        x = self.conv(x)

        return x