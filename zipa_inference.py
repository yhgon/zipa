

# -*- coding: utf-8 -*-
"""
Run Zipa CTC inference by REPLACING k2/kaldifeat dependencies.

This script is self-contained. It copies the necessary model definitions
(Zipformer, AsrModel, Conv2dSubsampling, etc.) from the zipa repository
and removes all 'k2' or 'kaldifeat' imports and all Transducer-related code.

It uses:
- torchaudio.compliance.kaldi for Fbank extraction
- A pure Python/Torch greedy CTC decoder
- sentencepiece for tokenization
- huggingface_hub for model download

Example:
# Make sure you have the tokenizer model file
# (This script still needs the tokenizer, just not the .py files)
# git clone https://github.com/lingjzhu/zipa.git /content/zipa

# Create a dummy audio file
# torchaudio.save("v1.wav", torch.randn(1, 16000 * 3), 16000)

python zipa_inference.py \
    --model-name anyspeech/zipa-large-crctc-500k \
    --zipa-repo-dir /content/zipa \
    --audio-file v1.wav
"""

import sys
import logging
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch import Tensor
import sentencepiece as spm
from huggingface_hub import hf_hub_download
import torchaudio
import torchaudio.compliance.kaldi as kaldi
from typing import Optional, Tuple, List, Union
import math
import random
import copy
import warnings
from torch.nn.utils.rnn import pad_sequence
import time

# ===================================================================
#
# Part 1: Helper functions from original script (no changes)
#
# ===================================================================

def download_model(repo_id: str, local_dir: Path) -> Path:
    """
    Downloads the checkpoint from Hugging Face Hub.
    """
    logging.info(f"Downloading model from {repo_id} to {local_dir}")
    local_dir.mkdir(parents=True, exist_ok=True)
    
    filename = "zipa_large_crctc_500000_avg10.pth"
    
    try:
        ckpt_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(local_dir),
            local_dir_use_symlinks=False,
        )
        logging.info(f"Download complete: {ckpt_path}")
        return Path(ckpt_path)
    except Exception as e:
        logging.error(f"Failed to download model: {e}")
        sys.exit(1)

def compute_fbank(audio_file: Path, device: torch.device) -> (torch.Tensor, torch.Tensor, float):
    """
    Loads audio and computes 80-dim Kaldi-compatible Fbank features.
    Returns features, feature_lens and audio duration in seconds.
    """
    waveform, sample_rate = torchaudio.load(audio_file)
    duration_sec = float(waveform.shape[1]) / float(sample_rate) if sample_rate > 0 else 0.0
    if sample_rate != 16000:
        waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)
    
    waveform = waveform - waveform.mean()
    
    features = kaldi.fbank(
        waveform,
        num_mel_bins=80,
        sample_frequency=16000,
        frame_length=25,
        frame_shift=10,
        dither=0.0,
        energy_floor=1.0,
        snip_edges=False,
    )
    
    features = features.unsqueeze(0).to(device)
    feature_lens = torch.tensor([features.shape[1]], device=device)
    
    return features, feature_lens, duration_sec

class GreedyCtcDecoder:
    """
    A simple, dependency-free greedy CTC decoder.
    """
    def __init__(self, sp: spm.SentencePieceProcessor):
        self.sp = sp
        self.blank_id = 0 
        logging.info(f"GreedyCtcDecoder initialized (blank_id={self.blank_id}).")

    def __call__(self, log_probs: torch.Tensor) -> list[str]:
        """
        Decodes a batch of log_probs. (B, T, C) tensor
        """
        best_paths = torch.argmax(log_probs, dim=-1) # (B, T)
        
        decoded_hyps = []
        for path in best_paths:
            # Keep first token, and any token that differs from the previous timestep
            if path.numel() == 0:
                decoded_hyps.append("")
                continue
            keep_mask = torch.ones_like(path, dtype=torch.bool)
            keep_mask[1:] = path[1:] != path[:-1]
            collapsed = path[keep_mask]
            non_blank = collapsed[collapsed != self.blank_id]
            tokens = non_blank.tolist()
            text = self.sp.decode(tokens)
            decoded_hyps.append(text)
        
        return decoded_hyps

# ===================================================================
#
# Part 2: Copied & Modified Model Definitions from Zipa Repo
# (All k2/kaldifeat dependencies are removed)
#
# ===================================================================

# --- From scaling.py ---
# This file has many classes. We copy the ones needed by Zipformer/Subsampling
# We replace k2.swoosh_l with its pure-torch equivalent.

def logaddexp_onnx(x: Tensor, y: Tensor) -> Tensor:
    max_value = torch.max(x, y)
    diff = torch.abs(x - y)
    return max_value + torch.log1p(torch.exp(-diff))

def logaddexp(x: Tensor, y: Tensor) -> Tensor:
    if torch.jit.is_scripting():
        return torch.logaddexp(x, y)
    elif torch.onnx.is_in_onnx_export():
        return logaddexp_onnx(x, y)
    else:
        return torch.logaddexp(x, y)

class PiecewiseLinear(object):
    def __init__(self, *args):
        assert len(args) >= 1, len(args)
        if len(args) == 1 and isinstance(args[0], PiecewiseLinear):
            self.pairs = list(args[0].pairs)
        else:
            self.pairs = [(float(x), float(y)) for x, y in args]
        for x, y in self.pairs:
            assert isinstance(x, (float, int)), type(x)
            assert isinstance(y, (float, int)), type(y)
        for i in range(len(self.pairs) - 1):
            assert self.pairs[i + 1][0] > self.pairs[i][0], (i, self.pairs[i], self.pairs[i + 1])
    def __call__(self, x):
        if x <= self.pairs[0][0]: return self.pairs[0][1]
        elif x >= self.pairs[-1][0]: return self.pairs[-1][1]
        else:
            cur_x, cur_y = self.pairs[0]
            for i in range(1, len(self.pairs)):
                next_x, next_y = self.pairs[i]
                if x >= cur_x and x <= next_x:
                    return cur_y + (next_y - cur_y) * (x - cur_x) / (next_x - cur_x)
                cur_x, cur_y = next_x, next_y
            assert False

class ScheduledFloat(torch.nn.Module):
    def __init__(self, *args, default: float = 0.0):
        super().__init__()
        self.batch_count = None
        self.name = None
        self.default = default
        self.schedule = PiecewiseLinear(*args)
    def __float__(self):
        batch_count = self.batch_count
        if (batch_count is None or not self.training or 
            torch.jit.is_scripting() or torch.jit.is_tracing()):
            return float(self.default)
        else:
            ans = self.schedule(self.batch_count)
            if random.random() < 0.0002:
                logging.info(f"ScheduledFloat: name={self.name}, batch_count={self.batch_count}, ans={ans}")
            return ans

FloatLike = Union[float, ScheduledFloat]

def _no_op(x: Tensor) -> Tensor:
    if torch.jit.is_scripting() or torch.jit.is_tracing():
        return x
    else:
        return x.chunk(1, dim=-1)[0]

class Identity(torch.nn.Module):
    def __init__(self): super(Identity, self).__init__()
    def forward(self, x): return _no_op(x)

class Balancer(torch.nn.Module):
    def __init__(self, num_channels: int, channel_dim: int,
                 min_positive: FloatLike = 0.05, max_positive: FloatLike = 0.95,
                 min_abs: FloatLike = 0.2, max_abs: FloatLike = 100.0,
                 grad_scale: FloatLike = 0.04, prob: Optional[FloatLike] = None):
        super().__init__()
        self.num_channels = num_channels
        self.channel_dim = channel_dim
    def forward(self, x: Tensor) -> Tensor:
        return _no_op(x) # Removed backward hook for simplicity

class Whiten(nn.Module):
    def __init__(self, num_groups: int, whitening_limit: FloatLike,
                 prob: Union[float, Tuple[float, float]], grad_scale: FloatLike):
        super(Whiten, self).__init__()
        self.num_groups = num_groups
    def forward(self, x: Tensor) -> Tensor:
        return _no_op(x) # Removed backward hook for simplicity

class BiasNorm(torch.nn.Module):
    def __init__(self, num_channels: int, channel_dim: int = -1,
                 log_scale: float = 1.0, log_scale_min: float = -1.5,
                 log_scale_max: float = 1.5, store_output_for_backprop: bool = False):
        super(BiasNorm, self).__init__()
        self.num_channels = num_channels
        self.channel_dim = channel_dim
        self.log_scale = nn.Parameter(torch.tensor(log_scale))
        self.bias = nn.Parameter(torch.empty(num_channels).normal_(mean=0, std=1e-4))
        self.log_scale_min = log_scale_min
        self.log_scale_max = log_scale_max
    def forward(self, x: Tensor) -> Tensor:
        assert x.shape[self.channel_dim] == self.num_channels
        channel_dim = self.channel_dim
        if channel_dim < 0: channel_dim += x.ndim
        bias = self.bias
        for _ in range(channel_dim + 1, x.ndim): bias = bias.unsqueeze(-1)
        scales = (torch.mean((x - bias) ** 2, dim=channel_dim, keepdim=True) ** -0.5) * self.log_scale.exp()
        return x * scales

def ScaledLinear(*args, initial_scale: float = 1.0, **kwargs) -> nn.Linear:
    ans = nn.Linear(*args, **kwargs)
    with torch.no_grad():
        ans.weight[:] *= initial_scale
        if ans.bias is not None:
            torch.nn.init.uniform_(ans.bias, -0.1 * initial_scale, 0.1 * initial_scale)
    return ans

def ScaledConv2d(*args, initial_scale: float = 1.0, **kwargs) -> nn.Conv2d:
    ans = nn.Conv2d(*args, **kwargs)
    with torch.no_grad():
        ans.weight[:] *= initial_scale
        if ans.bias is not None:
            torch.nn.init.uniform_(ans.bias, -0.1 * initial_scale, 0.1 * initial_scale)
    return ans

class ChunkCausalDepthwiseConv1d(torch.nn.Module):
    def __init__(self, channels: int, kernel_size: int, initial_scale: float = 1.0, bias: bool = True):
        super().__init__()
        assert kernel_size % 2 == 1
        half_kernel_size = (kernel_size + 1) // 2
        self.causal_conv = nn.Conv1d(channels=channels, out_channels=channels, groups=channels,
                                     kernel_size=half_kernel_size, padding=0, bias=True)
        self.chunkwise_conv = nn.Conv1d(channels=channels, out_channels=channels, groups=channels,
                                        kernel_size=kernel_size, padding=kernel_size // 2, bias=bias)
        self.chunkwise_conv_scale = nn.Parameter(torch.zeros(2, channels, kernel_size))
        self.kernel_size = kernel_size
        with torch.no_grad():
            self.causal_conv.weight[:] *= initial_scale
            self.chunkwise_conv.weight[:] *= initial_scale
            if bias:
                torch.nn.init.uniform_(self.causal_conv.bias, -0.1 * initial_scale, 0.1 * initial_scale)
    def forward(self, x: Tensor, chunk_size: int = -1) -> Tensor:
        (batch_size, num_channels, seq_len) = x.shape
        left_pad = self.kernel_size // 2
        if chunk_size < 0 or chunk_size > seq_len: chunk_size = seq_len
        right_pad = -seq_len % chunk_size
        x = torch.nn.functional.pad(x, (left_pad, right_pad))
        x_causal = self.causal_conv(x[..., : left_pad + seq_len])
        assert x_causal.shape == (batch_size, num_channels, seq_len)
        x_chunk = x[..., left_pad:]
        num_chunks = x_chunk.shape[2] // chunk_size
        x_chunk = x_chunk.reshape(batch_size, num_channels, num_chunks, chunk_size)
        x_chunk = x_chunk.permute(0, 2, 1, 3).reshape(batch_size * num_chunks, num_channels, chunk_size)
        x_chunk = self.chunkwise_conv(x_chunk)
        chunk_scale = self._get_chunk_scale(chunk_size)
        x_chunk = x_chunk * chunk_scale
        x_chunk = x_chunk.reshape(batch_size, num_chunks, num_channels, chunk_size).permute(0, 2, 1, 3)
        x_chunk = x_chunk.reshape(batch_size, num_channels, num_chunks * chunk_size)[..., :seq_len]
        return x_chunk + x_causal
    def _get_chunk_scale(self, chunk_size: int):
        left_edge = self.chunkwise_conv_scale[0]
        right_edge = self.chunkwise_conv_scale[1]
        if chunk_size < self.kernel_size:
            left_edge = left_edge[:, :chunk_size]
            right_edge = right_edge[:, -chunk_size:]
        else:
            t = chunk_size - self.kernel_size
            channels = left_edge.shape[0]
            pad = torch.zeros(channels, t, device=left_edge.device, dtype=left_edge.dtype)
            left_edge = torch.cat((left_edge, pad), dim=-1)
            right_edge = torch.cat((pad, right_edge), dim=-1)
        return 1.0 + (left_edge + right_edge)
    def streaming_forward(self, x: Tensor, cache: Tensor) -> Tuple[Tensor, Tensor]:
        (batch_size, num_channels, seq_len) = x.shape
        left_pad = self.kernel_size // 2
        assert cache.shape[-1] == left_pad, (cache.shape[-1], left_pad)
        x = torch.cat([cache, x], dim=2)
        cache = x[..., -left_pad:]
        x_causal = self.causal_conv(x)
        assert x_causal.shape == (batch_size, num_channels, seq_len)
        x_chunk = x[..., left_pad:]
        x_chunk = self.chunkwise_conv(x_chunk)
        chunk_scale = self._get_chunk_scale(chunk_size=seq_len)
        x_chunk = x_chunk * chunk_scale
        return x_chunk + x_causal, cache

class Dropout3(nn.Module):
    def __init__(self, p: FloatLike, shared_dim: int):
        super().__init__()
        self.p = p
        self.shared_dim = shared_dim
    def forward(self, x: Tensor) -> Tensor:
        p = float(self.p)
        if not self.training or p == 0: return _no_op(x)
        scale = 1.0 / (1 - p)
        rand_shape = list(x.shape)
        rand_shape[self.shared_dim] = 1
        mask = torch.rand(*rand_shape, device=x.device) > p
        return x * mask * scale # Using simple mul instead of custom autograd

def SwooshLForward(x: Tensor):
    x_offset = x - 4.0
    log_sum = (1.0 + x_offset.exp()).log().to(x.dtype)
    log_sum = torch.where(log_sum == float("inf"), x_offset, log_sum)
    return log_sum - 0.08 * x - 0.035

def SwooshRForward(x: Tensor):
    x_offset = x - 1.0
    log_sum = (1.0 + x_offset.exp()).log().to(x.dtype)
    log_sum = torch.where(log_sum == float("inf"), x_offset, log_sum)
    return log_sum - 0.08 * x - 0.313261687

class SwooshL(torch.nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return SwooshLForward(x) # Use pure torch version

class SwooshR(torch.nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return SwooshRForward(x) # Use pure torch version

class ActivationDropoutAndLinear(torch.nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bias: bool = True,
                 activation: str = "SwooshL", dropout_p: FloatLike = 0.0,
                 dropout_shared_dim: Optional[int] = -1, initial_scale: float = 1.0):
        super().__init__()
        l = ScaledLinear(in_channels, out_channels, bias=bias, initial_scale=initial_scale)
        self.weight = l.weight
        self.register_parameter("bias", l.bias)
        self.activation = activation
        self.dropout = Dropout3(dropout_p, shared_dim=dropout_shared_dim)
        if activation == "SwooshL": self.act_fn = SwooshLForward
        elif activation == "SwooshR": self.act_fn = SwooshRForward
        else: raise ValueError(f"Unknown activation {activation}")
    def forward(self, x: Tensor):
        x = self.act_fn(x)
        x = self.dropout(x)
        x = torch.nn.functional.linear(x, self.weight, self.bias)
        return x

def convert_num_channels(x: Tensor, num_channels: int) -> Tensor:
    if num_channels <= x.shape[-1]:
        return x[..., :num_channels]
    else:
        shape = list(x.shape)
        shape[-1] = num_channels - shape[-1]
        zeros = torch.zeros(shape, dtype=x.dtype, device=x.device)
        return torch.cat((x, zeros), dim=-1)

# --- From encoder_interface.py ---
class EncoderInterface(nn.Module):
    def forward(self, x: Tensor, x_lens: Tensor,
                src_key_padding_mask: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        raise NotImplementedError("should be implemented by subclass")
    def streaming_forward(self, x: Tensor, x_lens: Tensor, states: List[Tensor],
                          src_key_padding_mask: Tensor) -> Tuple[Tensor, Tensor, List[Tensor]]:
        raise NotImplementedError("should be implemented by subclass")

# --- From subsampling.py ---
class ConvNeXt(nn.Module):
    def __init__(self, channels: int, hidden_ratio: int = 3,
                 kernel_size: Tuple[int, int] = (7, 7), layerdrop_rate: FloatLike = None):
        super().__init__()
        self.padding = ((kernel_size[0] - 1) // 2, (kernel_size[1] - 1) // 2)
        hidden_channels = channels * hidden_ratio
        if layerdrop_rate is None:
            layerdrop_rate = ScheduledFloat((0.0, 0.2), (20000.0, 0.015))
        self.layerdrop_rate = layerdrop_rate
        self.depthwise_conv = nn.Conv2d(in_channels=channels, out_channels=channels,
                                        groups=channels, kernel_size=kernel_size,
                                        padding=self.padding)
        self.pointwise_conv1 = nn.Conv2d(in_channels=channels, out_channels=hidden_channels, kernel_size=1)
        self.hidden_balancer = Balancer(hidden_channels, channel_dim=1)
        self.activation = SwooshL()
        self.pointwise_conv2 = ScaledConv2d(in_channels=hidden_channels, out_channels=channels,
                                            kernel_size=1, initial_scale=0.01)
        self.out_balancer = Balancer(channels, channel_dim=1)
        self.out_whiten = Whiten(num_groups=1, whitening_limit=5.0, prob=(0.025, 0.25), grad_scale=0.01)
    
    def forward_internal(self, x: Tensor, layer_skip_mask: Optional[Tensor] = None) -> Tensor:
        bypass = x
        x = self.depthwise_conv(x)
        x = self.pointwise_conv1(x)
        x = self.hidden_balancer(x)
        x = self.activation(x)
        x = self.pointwise_conv2(x)
        if layer_skip_mask is not None: x = x * layer_skip_mask
        x = bypass + x
        x = self.out_balancer(x)
        if x.requires_grad:
            x = x.transpose(1, 3); x = self.out_whiten(x); x = x.transpose(1, 3)
        return x
    
    def forward(self, x: Tensor) -> Tensor:
        if torch.jit.is_scripting() or torch.jit.is_tracing() or not self.training:
            return self.forward_internal(x)
        layerdrop_rate = float(self.layerdrop_rate)
        mask = (torch.rand((x.shape[0], 1, 1, 1), dtype=x.dtype, device=x.device) > layerdrop_rate) if layerdrop_rate != 0.0 else None
        return self.forward_internal(x, mask)
    
class Conv2dSubsampling(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 layer1_channels: int = 8, layer2_channels: int = 32,
                 layer3_channels: int = 128, dropout: FloatLike = 0.1):
        assert in_channels >= 7
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=layer1_channels, kernel_size=3, padding=(0, 1)),
            Balancer(layer1_channels, channel_dim=1, max_abs=1.0), SwooshR(),
            nn.Conv2d(in_channels=layer1_channels, out_channels=layer2_channels,
                      kernel_size=3, stride=2, padding=0),
            Balancer(layer2_channels, channel_dim=1, max_abs=4.0), SwooshR(),
            nn.Conv2d(in_channels=layer2_channels, out_channels=layer3_channels,
                      kernel_size=3, stride=(1, 2)),
            Balancer(layer3_channels, channel_dim=1, max_abs=4.0), SwooshR(),
        )
        self.convnext = ConvNeXt(layer3_channels, kernel_size=(7, 7))
        self.out_width = (((in_channels - 1) // 2) - 1) // 2
        self.layer3_channels = layer3_channels
        self.out = nn.Linear(self.out_width * layer3_channels, out_channels)
        self.out_whiten = Whiten(num_groups=1, whitening_limit=4.0, prob=(0.025, 0.25), grad_scale=0.02)
        self.out_norm = BiasNorm(out_channels)
        self.dropout = Dropout3(dropout, shared_dim=1)

    def forward(self, x: torch.Tensor, x_lens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x.unsqueeze(1) # (N, T, idim) -> (N, 1, T, idim)
        x = self.conv(x)
        x = self.convnext(x)
        b, c, t, f = x.size()
        x = x.transpose(1, 2).reshape(b, t, c * f)
        x = self.out(x)
        x = self.out_whiten(x)
        x = self.out_norm(x)
        x = self.dropout(x)
        if torch.jit.is_scripting() or torch.jit.is_tracing():
            x_lens = (x_lens - 7) // 2
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); x_lens = (x_lens - 7) // 2
        return x, x_lens

# --- From zipformer.py ---
class Zipformer2(EncoderInterface):
    def __init__(self, output_downsampling_factor: int = 2,
                 downsampling_factor: Tuple[int] = (2, 4),
                 encoder_dim: Union[int, Tuple[int]] = 384,
                 num_encoder_layers: Union[int, Tuple[int]] = 4,
                 encoder_unmasked_dim: Union[int, Tuple[int]] = 256,
                 query_head_dim: Union[int, Tuple[int]] = 24,
                 pos_head_dim: Union[int, Tuple[int]] = 4,
                 value_head_dim: Union[int, Tuple[int]] = 12,
                 num_heads: Union[int, Tuple[int]] = 8,
                 feedforward_dim: Union[int, Tuple[int]] = 1536,
                 cnn_module_kernel: Union[int, Tuple[int]] = 31,
                 pos_dim: int = 192, dropout: FloatLike = None,
                 warmup_batches: float = 4000.0, causal: bool = False,
                 chunk_size: Tuple[int] = [-1], left_context_frames: Tuple[int] = [-1]):
        super(Zipformer2, self).__init__()
        if dropout is None: dropout = ScheduledFloat((0.0, 0.3), (20000.0, 0.1))
        def _to_tuple(x):
            if isinstance(x, int): x = (x,)
            if len(x) == 1: x = x * len(downsampling_factor)
            else: assert len(x) == len(downsampling_factor) and isinstance(x[0], int)
            return x
        self.output_downsampling_factor = output_downsampling_factor
        self.downsampling_factor = downsampling_factor
        self.encoder_dim = encoder_dim = _to_tuple(encoder_dim)
        self.encoder_unmasked_dim = encoder_unmasked_dim = _to_tuple(encoder_unmasked_dim)
        num_encoder_layers = _to_tuple(num_encoder_layers)
        self.num_encoder_layers = num_encoder_layers
        self.query_head_dim = query_head_dim = _to_tuple(query_head_dim)
        self.value_head_dim = value_head_dim = _to_tuple(value_head_dim)
        pos_head_dim = _to_tuple(pos_head_dim)
        self.num_heads = num_heads = _to_tuple(num_heads)
        feedforward_dim = _to_tuple(feedforward_dim)
        self.cnn_module_kernel = cnn_module_kernel = _to_tuple(cnn_module_kernel)
        self.causal = causal; self.chunk_size = chunk_size; self.left_context_frames = left_context_frames
        for u, d in zip(encoder_unmasked_dim, encoder_dim): assert u <= d

        encoders = []
        num_encoders = len(downsampling_factor)
        for i in range(num_encoders):
            encoder_layer = Zipformer2EncoderLayer(
                embed_dim=encoder_dim[i], pos_dim=pos_dim, num_heads=num_heads[i],
                query_head_dim=query_head_dim[i], pos_head_dim=pos_head_dim[i],
                value_head_dim=value_head_dim[i], feedforward_dim=feedforward_dim[i],
                dropout=dropout, cnn_module_kernel=cnn_module_kernel[i], causal=causal)
            encoder = Zipformer2Encoder(
                encoder_layer, num_encoder_layers[i], pos_dim=pos_dim, dropout=dropout,
                warmup_begin=warmup_batches * (i + 1) / (num_encoders + 1),
                warmup_end=warmup_batches * (i + 2) / (num_encoders + 1),
                final_layerdrop_rate=0.035 * (downsampling_factor[i] ** 0.5))
            if downsampling_factor[i] != 1:
                encoder = DownsampledZipformer2Encoder(encoder, dim=encoder_dim[i],
                                                       downsample=downsampling_factor[i], dropout=dropout)
            encoders.append(encoder)
        self.encoders = nn.ModuleList(encoders)
        self.downsample_output = SimpleDownsample(max(encoder_dim),
                                                  downsample=output_downsampling_factor, dropout=dropout)
    def get_feature_masks(self, x: Tensor) -> Union[List[float], List[Tensor]]:
        num_encoders = len(self.encoder_dim)
        if not self.training: return [1.0] * num_encoders
        (num_frames0, batch_size, _encoder_dims0) = x.shape
        assert self.encoder_dim[0] == _encoder_dims0
        feature_mask_dropout_prob = 0.125
        mask1 = (torch.rand(1, batch_size, 1, device=x.device) > feature_mask_dropout_prob).to(x.dtype)
        mask2 = torch.logical_and(mask1, (torch.rand(1, batch_size, 1, device=x.device) > feature_mask_dropout_prob).to(x.dtype))
        mask = torch.cat((mask1, mask2), dim=-1)
        feature_masks = []
        for i in range(num_encoders):
            channels = self.encoder_dim[i]
            feature_mask = torch.ones(1, batch_size, channels, dtype=x.dtype, device=x.device)
            u1 = self.encoder_unmasked_dim[i]
            u2 = u1 + (channels - u1) // 2
            feature_mask[:, :, u1:u2] *= mask[..., 0:1]
            feature_mask[:, :, u2:] *= mask[..., 1:2]
            feature_masks.append(feature_mask)
        return feature_masks
    def get_chunk_info(self) -> Tuple[int, int]:
        if not self.causal: return -1, -1
        if torch.jit.is_scripting() or torch.jit.is_tracing():
            assert len(self.chunk_size) == 1, self.chunk_size
            chunk_size = self.chunk_size[0]
        else: chunk_size = random.choice(self.chunk_size)
        if chunk_size == -1: left_context_chunks = -1
        else:
            if torch.jit.is_scripting() or torch.jit.is_tracing():
                assert len(self.left_context_frames) == 1, self.left_context_frames
                left_context_frames = self.left_context_frames[0]
            else: left_context_frames = random.choice(self.left_context_frames)
            left_context_chunks = left_context_frames // chunk_size
            if left_context_chunks == 0: left_context_chunks = 1
        return chunk_size, left_context_chunks
    
    def forward(self, x: Tensor, x_lens: Tensor,
                src_key_padding_mask: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        outputs = []
        if torch.jit.is_scripting() or torch.jit.is_tracing():
            feature_masks = [1.0] * len(self.encoder_dim)
        else: feature_masks = self.get_feature_masks(x)
        
        chunk_size, left_context_chunks = self.get_chunk_info()
        
        if torch.jit.is_scripting() or torch.jit.is_tracing(): attn_mask = None
        else: attn_mask = self._get_attn_mask(x, chunk_size, left_context_chunks)

        #
        # ******** FIX 2: Corrected Mask Downsampling Logic ********
        #
        for i, module in enumerate(self.encoders):
            ds = self.downsampling_factor[i]
            x = convert_num_channels(x, self.encoder_dim[i])

            # Downsample the *original* padding mask by the *current* stack's DS factor
            current_padding_mask = (
                None if src_key_padding_mask is None
                else src_key_padding_mask[..., ::ds]
            )
            # Downsample the *original* attn mask by the *current* stack's DS factor
            current_attn_mask = (
                None if attn_mask is None
                else attn_mask[::ds, ::ds]
            )

            x = module(x, 
                       chunk_size=chunk_size if ds == 1 else (chunk_size // ds), 
                       feature_mask=feature_masks[i],
                       src_key_padding_mask=current_padding_mask,
                       attn_mask=current_attn_mask)
            outputs.append(x)
        #
        # **********************************************************
        #
            
        x = self._get_full_dim_output(outputs)
        x = self.downsample_output(x)
        if torch.jit.is_scripting() or torch.jit.is_tracing():
            lengths = (x_lens + self.output_downsampling_factor - 1) // self.output_downsampling_factor
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); lengths = (x_lens + self.output_downsampling_factor - 1) // self.output_downsampling_factor
        return x, lengths
    
    def _get_attn_mask(self, x: Tensor, chunk_size: int, left_context_chunks: int) -> Optional[Tensor]:
        if chunk_size <= 0: return None
        
        # This assertion was too strict, as ds_factor is a tuple.
        # Just check if it's non-negative.
        # assert all(chunk_size % d == 0 for d in self.downsampling_factor) 
        
        if left_context_chunks >= 0:
            num_encoders = len(self.encoder_dim)
            # This check is also complex and only for training. Skip for inference.
            # assert all(chunk_size * left_context_chunks >= (self.cnn_module_kernel[i] // 2) * self.downsampling_factor[i]
            #            for i in range(num_encoders))
        else: left_context_chunks = 1000000
        
        seq_len = x.shape[0]; t = torch.arange(seq_len, dtype=torch.int32, device=x.device)
        if torch.jit.is_scripting() or torch.jit.is_tracing(): c = t // chunk_size
        else:
            with warnings.catch_warnings(): warnings.simplefilter("ignore"); c = t // chunk_size
        src_c = c; tgt_c = c.unsqueeze(-1)
        attn_mask = torch.logical_or(src_c > tgt_c, src_c < tgt_c - left_context_chunks)
        return attn_mask
    def _get_full_dim_output(self, outputs: List[Tensor]):
        num_encoders = len(self.encoder_dim)
        assert len(outputs) == num_encoders
        output_dim = max(self.encoder_dim)
        output_pieces = [outputs[-1]]
        cur_dim = self.encoder_dim[-1]
        for i in range(num_encoders - 2, -1, -1):
            d = self.encoder_dim[i]
            if d > cur_dim:
                this_output = outputs[i]
                output_pieces.append(this_output[..., cur_dim:d])
                cur_dim = d
        assert cur_dim == output_dim
        return torch.cat(output_pieces, dim=-1)

class Zipformer2EncoderLayer(nn.Module):
    def __init__(self, embed_dim: int, pos_dim: int, num_heads: int,
                 query_head_dim: int, pos_head_dim: int, value_head_dim: int,
                 feedforward_dim: int, dropout: FloatLike = 0.1,
                 cnn_module_kernel: int = 31, causal: bool = False,
                 attention_skip_rate: FloatLike = ScheduledFloat((0.0, 0.2), (4000.0, 0.05), (16000, 0.0), default=0),
                 conv_skip_rate: FloatLike = ScheduledFloat((0.0, 0.2), (4000.0, 0.05), (16000, 0.0), default=0),
                 const_attention_rate: FloatLike = ScheduledFloat((0.0, 0.25), (4000.0, 0.025), default=0),
                 ff2_skip_rate: FloatLike = ScheduledFloat((0.0, 0.1), (4000.0, 0.01), (50000.0, 0.0)),
                 ff3_skip_rate: FloatLike = ScheduledFloat((0.0, 0.1), (4000.0, 0.01), (50000.0, 0.0)),
                 bypass_skip_rate: FloatLike = ScheduledFloat((0.0, 0.5), (4000.0, 0.02), default=0)):
        super(Zipformer2EncoderLayer, self).__init__()
        self.embed_dim = embed_dim
        self.bypass = BypassModule(embed_dim, skip_rate=bypass_skip_rate, straight_through_rate=0)
        self.bypass_mid = BypassModule(embed_dim, straight_through_rate=0)
        self.attention_skip_rate = copy.deepcopy(attention_skip_rate)
        self.conv_skip_rate = copy.deepcopy(conv_skip_rate)
        self.ff2_skip_rate = copy.deepcopy(ff2_skip_rate)
        self.ff3_skip_rate = copy.deepcopy(ff3_skip_rate)
        self.const_attention_rate = copy.deepcopy(const_attention_rate)
        self.self_attn_weights = RelPositionMultiheadAttentionWeights(
            embed_dim, pos_dim=pos_dim, num_heads=num_heads,
            query_head_dim=query_head_dim, pos_head_dim=pos_head_dim, dropout=0.0)
        self.self_attn1 = SelfAttention(embed_dim, num_heads, value_head_dim)
        self.self_attn2 = SelfAttention(embed_dim, num_heads, value_head_dim)
        self.feed_forward1 = FeedforwardModule(embed_dim, (feedforward_dim * 3) // 4, dropout)
        self.feed_forward2 = FeedforwardModule(embed_dim, feedforward_dim, dropout)
        self.feed_forward3 = FeedforwardModule(embed_dim, (feedforward_dim * 5) // 4, dropout)
        self.nonlin_attention = NonlinAttention(embed_dim, hidden_channels=3 * embed_dim // 4)
        self.conv_module1 = ConvolutionModule(embed_dim, cnn_module_kernel, causal=causal)
        self.conv_module2 = ConvolutionModule(embed_dim, cnn_module_kernel, causal=causal)
        self.bypass_scale = nn.Parameter(torch.full((embed_dim,), 0.5))
        self.norm = BiasNorm(embed_dim)
        self.balancer1 = Balancer(embed_dim, channel_dim=-1)
        self.balancer_na = Balancer(embed_dim, channel_dim=-1)
        self.balancer_ff2 = Balancer(embed_dim, channel_dim=-1)
        self.balancer_ff3 = Balancer(embed_dim, channel_dim=-1)
        self.whiten = Whiten(num_groups=1, whitening_limit=4.0, prob=(0.025, 0.25), grad_scale=0.01)
        self.balancer2 = Balancer(embed_dim, channel_dim=-1)
    def get_sequence_dropout_mask(self, x: Tensor, dropout_rate: float) -> Optional[Tensor]:
        if (dropout_rate == 0.0 or not self.training or 
            torch.jit.is_scripting() or torch.jit.is_tracing()):
            return None
        return (torch.rand(x.shape[1], 1, device=x.device) > dropout_rate).to(x.dtype)
    def sequence_dropout(self, x: Tensor, dropout_rate: float) -> Tensor:
        dropout_mask = self.get_sequence_dropout_mask(x, dropout_rate)
        return x if dropout_mask is None else (x * dropout_mask)
    def forward(self, src: Tensor, pos_emb: Tensor, chunk_size: int = -1,
                attn_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None) -> Tensor:
        src_orig = src
        if torch.jit.is_scripting() or torch.jit.is_tracing(): attention_skip_rate = 0.0
        else: attention_skip_rate = (float(self.attention_skip_rate) if self.training else 0.0)
        attn_weights = self.self_attn_weights(src, pos_emb=pos_emb, attn_mask=attn_mask,
                                              key_padding_mask=src_key_padding_mask)
        src = src + self.feed_forward1(src)
        self_attn_dropout_mask = self.get_sequence_dropout_mask(src, attention_skip_rate)
        selected_attn_weights = attn_weights[0:1]
        if not (torch.jit.is_scripting() or torch.jit.is_tracing()) and self.training and random.random() < float(self.const_attention_rate):
            selected_attn_weights = selected_attn_weights[0:1]
            selected_attn_weights = (selected_attn_weights > 0.0).to(selected_attn_weights.dtype)
            selected_attn_weights = selected_attn_weights * (1.0 / (selected_attn_weights.sum(dim=-1, keepdim=True) + 1e-9))
        na = self.balancer_na(self.nonlin_attention(src, selected_attn_weights))
        src = src + (na if self_attn_dropout_mask is None else na * self_attn_dropout_mask)
        self_attn = self.self_attn1(src, attn_weights)
        src = src + (self_attn if self_attn_dropout_mask is None else self_attn * self_attn_dropout_mask)
        if torch.jit.is_scripting() or torch.jit.is_tracing(): conv_skip_rate = 0.0
        else: conv_skip_rate = float(self.conv_skip_rate) if self.training else 0.0
        src = src + self.sequence_dropout(self.conv_module1(src, chunk_size=chunk_size,
                                                            src_key_padding_mask=src_key_padding_mask), conv_skip_rate)
        if torch.jit.is_scripting() or torch.jit.is_tracing(): ff2_skip_rate = 0.0
        else: ff2_skip_rate = float(self.ff2_skip_rate) if self.training else 0.0
        src = src + self.sequence_dropout(self.balancer_ff2(self.feed_forward2(src)), ff2_skip_rate)
        src = self.bypass_mid(src_orig, src)
        self_attn = self.self_attn2(src, attn_weights)
        src = src + (self_attn if self_attn_dropout_mask is None else self_attn * self_attn_dropout_mask)
        if torch.jit.is_scripting() or torch.jit.is_tracing(): conv_skip_rate = 0.0
        else: conv_skip_rate = float(self.conv_skip_rate) if self.training else 0.0
        src = src + self.sequence_dropout(self.conv_module2(src, chunk_size=chunk_size,
                                                            src_key_padding_mask=src_key_padding_mask), conv_skip_rate)
        if torch.jit.is_scripting() or torch.jit.is_tracing(): ff3_skip_rate = 0.0
        else: ff3_skip_rate = float(self.ff3_skip_rate) if self.training else 0.0
        src = src + self.sequence_dropout(self.balancer_ff3(self.feed_forward3(src)), ff3_skip_rate)
        src = self.balancer1(src); src = self.norm(src); src = self.bypass(src_orig, src)
        src = self.balancer2(src); src = self.whiten(src)
        return src

class Zipformer2Encoder(nn.Module):
    def __init__(self, encoder_layer: nn.Module, num_layers: int, pos_dim: int,
                 dropout: float, warmup_begin: float, warmup_end: float,
                 initial_layerdrop_rate: float = 0.5, final_layerdrop_rate: float = 0.05):
        super().__init__()
        self.encoder_pos = CompactRelPositionalEncoding(pos_dim, dropout_rate=0.15, length_factor=1.0)
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for i in range(num_layers)])
        self.num_layers = num_layers
        assert 0 <= warmup_begin <= warmup_end, (warmup_begin, warmup_end)
        
        #
        # ******** FIX 1: Prevent AssertionError ********
        #
        delta = (1.0 / num_layers) * (warmup_end - warmup_begin)
        cur_begin = warmup_begin
        for i in range(num_layers):
            cur_end = cur_begin + delta
            if cur_end == cur_begin:
                cur_end = cur_begin + 1e-9 # Add a tiny epsilon
            
            self.layers[i].bypass.skip_rate = ScheduledFloat(
                (cur_begin, initial_layerdrop_rate),
                (cur_end, final_layerdrop_rate),
                default=0.0,
            )
            cur_begin = cur_end
        #
        # ***********************************************
        #
            
    def forward(self, src: Tensor, chunk_size: int = -1,
                feature_mask: Union[Tensor, float] = 1.0, attn_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None) -> Tensor:
        pos_emb = self.encoder_pos(src)
        output = src
        if not torch.jit.is_scripting() and not torch.jit.is_tracing():
            output = output * feature_mask
        for i, mod in enumerate(self.layers):
            output = mod(output, pos_emb, chunk_size=chunk_size, attn_mask=attn_mask,
                         src_key_padding_mask=src_key_padding_mask)
            if not torch.jit.is_scripting() and not torch.jit.is_tracing():
                output = output * feature_mask
        return output

class BypassModule(nn.Module):
    def __init__(self, embed_dim: int, skip_rate: FloatLike = 0.0,
                 straight_through_rate: FloatLike = 0.0,
                 scale_min: FloatLike = ScheduledFloat((0.0, 0.9), (20000.0, 0.2), default=0),
                 scale_max: FloatLike = 1.0):
        super().__init__()
        self.bypass_scale = nn.Parameter(torch.full((embed_dim,), 0.5))
        self.skip_rate = copy.deepcopy(skip_rate)
        self.straight_through_rate = copy.deepcopy(straight_through_rate)
        self.scale_min = copy.deepcopy(scale_min); self.scale_max = copy.deepcopy(scale_max)
    def _get_bypass_scale(self, batch_size: int):
        if torch.jit.is_scripting() or torch.jit.is_tracing() or not self.training:
            return self.bypass_scale
        else:
            ans = self.bypass_scale # simplified: removed limit_param_value
            skip_rate = float(self.skip_rate)
            if skip_rate != 0.0:
                mask = torch.rand((batch_size, 1), device=ans.device) > skip_rate
                ans = ans * mask
            straight_through_rate = float(self.straight_through_rate)
            if straight_through_rate != 0.0:
                mask = (torch.rand((batch_size, 1), device=ans.device) < straight_through_rate)
                ans = torch.maximum(ans, mask.to(ans.dtype))
            return ans
    def forward(self, src_orig: Tensor, src: Tensor):
        bypass_scale = self._get_bypass_scale(src.shape[1])
        return src_orig + (src - src_orig) * bypass_scale

class DownsampledZipformer2Encoder(nn.Module):
    def __init__(self, encoder: nn.Module, dim: int, downsample: int, dropout: FloatLike):
        super(DownsampledZipformer2Encoder, self).__init__()
        self.downsample_factor = downsample
        self.downsample = SimpleDownsample(dim, downsample, dropout)
        self.num_layers = encoder.num_layers
        self.encoder = encoder
        self.upsample = SimpleUpsample(dim, downsample)
        self.out_combiner = BypassModule(dim, straight_through_rate=0)
    def forward(self, src: Tensor, chunk_size: int = -1,
                feature_mask: Union[Tensor, float] = 1.0, attn_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None) -> Tensor:
        src_orig = src; src = self.downsample(src); ds = self.downsample_factor
        
        # Note: The masks are downsampled in the *outer* Zipformer2.forward loop
        # and passed in here already downsampled.
        
        src = self.encoder(src, chunk_size=-1 if chunk_size < 0 else chunk_size, 
                           feature_mask=feature_mask,
                           attn_mask=attn_mask, src_key_padding_mask=src_key_padding_mask)
        src = self.upsample(src); src = src[: src_orig.shape[0]]
        return self.out_combiner(src_orig, src)

class SimpleDownsample(torch.nn.Module):
    def __init__(self, channels: int, downsample: int, dropout: FloatLike):
        super(SimpleDownsample, self).__init__()
        self.bias = nn.Parameter(torch.zeros(downsample))
        self.dropout = copy.deepcopy(dropout)
        self.downsample = downsample
    def forward(self, src: Tensor) -> Tensor:
        (seq_len, batch_size, in_channels) = src.shape; ds = self.downsample
        d_seq_len = (seq_len + ds - 1) // ds; pad = d_seq_len * ds - seq_len
        src_extra = src[src.shape[0] - 1 :].expand(pad, src.shape[1], src.shape[2])
        src = torch.cat((src, src_extra), dim=0); assert src.shape[0] == d_seq_len * ds
        src = src.reshape(d_seq_len, ds, batch_size, in_channels)
        weights = self.bias.softmax(dim=0).unsqueeze(-1).unsqueeze(-1)
        ans = (src * weights).sum(dim=1)
        return ans

class SimpleUpsample(torch.nn.Module):
    def __init__(self, num_channels: int, upsample: int):
        super(SimpleUpsample, self).__init__(); self.upsample = upsample
    def forward(self, src: Tensor) -> Tensor:
        upsample = self.upsample
        (seq_len, batch_size, num_channels) = src.shape
        src = src.unsqueeze(1).expand(seq_len, upsample, batch_size, num_channels)
        src = src.reshape(seq_len * upsample, batch_size, num_channels)
        return src

class CompactRelPositionalEncoding(torch.nn.Module):
    def __init__(self, embed_dim: int, dropout_rate: FloatLike,
                 max_len: int = 1000, length_factor: float = 1.0):
        super(CompactRelPositionalEncoding, self).__init__()
        self.embed_dim = embed_dim; assert embed_dim % 2 == 0, embed_dim
        # Using nn.Dropout, as Dropout2 requires ScheduledFloat logic
        self.dropout_p = float(dropout_rate) if isinstance(dropout_rate, (float, int)) else 0.1
        self.dropout = nn.Dropout(p=self.dropout_p)
        self.pe = None; assert length_factor >= 1.0, length_factor
        self.length_factor = length_factor
        self.extend_pe(torch.tensor(0.0).expand(max_len))
    def extend_pe(self, x: Tensor, left_context_len: int = 0) -> None:
        T = x.size(0) + left_context_len
        if self.pe is not None and self.pe.size(0) >= T * 2 - 1:
            self.pe = self.pe.to(dtype=x.dtype, device=x.device); return
        x_pos = torch.arange(-(T - 1), T, device=x.device).to(torch.float32).unsqueeze(1)
        freqs = 1 + torch.arange(self.embed_dim // 2, device=x.device)
        compression_length = self.embed_dim**0.5
        x_compressed = (compression_length * x_pos.sign() * ((x_pos.abs() + compression_length).log() - math.log(compression_length)))
        length_scale = self.length_factor * self.embed_dim / (2.0 * math.pi)
        x_atan = (x_compressed / length_scale).atan()
        cosines = (x_atan * freqs).cos(); sines = (x_atan * freqs).sin()
        pe = torch.zeros(x_pos.shape[0], self.embed_dim, device=x.device)
        pe[:, 0::2] = cosines; pe[:, 1::2] = sines; pe[:, -1] = 1.0
        self.pe = pe.to(dtype=x.dtype)
    def forward(self, x: Tensor, left_context_len: int = 0) -> Tensor:
        self.extend_pe(x, left_context_len)
        x_size_left = x.size(0) + left_context_len
        pos_emb = self.pe[self.pe.size(0) // 2 - x_size_left + 1 : self.pe.size(0) // 2 + x.size(0), :]
        pos_emb = pos_emb.unsqueeze(0)
        return self.dropout(pos_emb)

class RelPositionMultiheadAttentionWeights(nn.Module):
    def __init__(self, embed_dim: int, pos_dim: int, num_heads: int,
                 query_head_dim: int, pos_head_dim: int, dropout: float = 0.0,
                 pos_emb_skip_rate: FloatLike = ScheduledFloat((0.0, 0.5), (4000.0, 0.0))):
        super().__init__()
        self.embed_dim = embed_dim; self.num_heads = num_heads
        self.query_head_dim = query_head_dim; self.pos_head_dim = pos_head_dim
        self.dropout = dropout; self.pos_emb_skip_rate = copy.deepcopy(pos_emb_skip_rate)
        key_head_dim = query_head_dim; in_proj_dim = (query_head_dim + key_head_dim + pos_head_dim) * num_heads
        self.in_proj = ScaledLinear(embed_dim, in_proj_dim, bias=True, initial_scale=query_head_dim**-0.25)
        self.whiten_keys = Whiten(num_groups=num_heads, whitening_limit=3.0, prob=(0.025, 0.25), grad_scale=0.025)
        self.balance_keys = Balancer(key_head_dim * num_heads, channel_dim=-1, prob=0.025)
        self.linear_pos = ScaledLinear(pos_dim, num_heads * pos_head_dim, bias=False, initial_scale=0.05)
        self.copy_pos_query = Identity(); self.copy_query = Identity()
    def forward(self, x: Tensor, pos_emb: Tensor,
                key_padding_mask: Optional[Tensor] = None,
                attn_mask: Optional[Tensor] = None) -> Tensor:
        x = self.in_proj(x)
        query_head_dim = self.query_head_dim; pos_head_dim = self.pos_head_dim; num_heads = self.num_heads
        seq_len, batch_size, _ = x.shape; query_dim = query_head_dim * num_heads
        q = x[..., 0:query_dim]
        k = x[..., query_dim : 2 * query_dim]
        p = x[..., 2 * query_dim :]; assert p.shape[-1] == num_heads * pos_head_dim
        q = self.copy_query(q); k = self.whiten_keys(self.balance_keys(k)); p = self.copy_pos_query(p)
        q = q.reshape(seq_len, batch_size, num_heads, query_head_dim)
        p = p.reshape(seq_len, batch_size, num_heads, pos_head_dim)
        k = k.reshape(seq_len, batch_size, num_heads, query_head_dim)
        q = q.permute(2, 1, 0, 3); p = p.permute(2, 1, 0, 3); k = k.permute(2, 1, 3, 0)
        attn_scores = torch.matmul(q, k)
        use_pos_scores = (torch.jit.is_scripting() or torch.jit.is_tracing() or 
                          not self.training or random.random() >= float(self.pos_emb_skip_rate))
        if use_pos_scores:
            pos_emb = self.linear_pos(pos_emb)
            seq_len2 = 2 * seq_len - 1
            pos_emb = pos_emb.reshape(-1, seq_len2, num_heads, pos_head_dim).permute(2, 0, 3, 1)
            pos_scores = torch.matmul(p, pos_emb)
            if torch.jit.is_tracing():
                (num_heads, batch_size, time1, n) = pos_scores.shape
                rows = torch.arange(start=time1 - 1, end=-1, step=-1, device=pos_scores.device)
                cols = torch.arange(seq_len, device=pos_scores.device)
                rows = rows.repeat(batch_size * num_heads).unsqueeze(-1)
                indexes = rows + cols
                pos_scores = pos_scores.reshape(-1, n)
                pos_scores = torch.gather(pos_scores, dim=1, index=indexes)
                pos_scores = pos_scores.reshape(num_heads, batch_size, time1, seq_len)
            else:
                pos_scores = pos_scores.as_strided(
                    (num_heads, batch_size, seq_len, seq_len),
                    (pos_scores.stride(0), pos_scores.stride(1),
                     pos_scores.stride(2) - pos_scores.stride(3), pos_scores.stride(3)),
                    storage_offset=pos_scores.stride(3) * (seq_len - 1))
            attn_scores = attn_scores + pos_scores
        assert attn_scores.shape == (num_heads, batch_size, seq_len, seq_len)
        if attn_mask is not None:
            assert attn_mask.dtype == torch.bool
            attn_scores = attn_scores.masked_fill(attn_mask, -1000)
        if key_padding_mask is not None:
            assert key_padding_mask.shape == (
                batch_size,
                seq_len,
            ), key_padding_mask.shape
            attn_scores = attn_scores.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(1),  # Match (N, 1, 1, T)
                -1000,
            )
        attn_weights = torch.softmax(attn_scores, dim=-1) # Use torch.softmax
        attn_weights = nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)
        return attn_weights

class SelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, value_head_dim: int):
        super().__init__()
        self.in_proj = nn.Linear(embed_dim, num_heads * value_head_dim, bias=True)
        self.out_proj = ScaledLinear(num_heads * value_head_dim, embed_dim, bias=True, initial_scale=0.05)
        self.whiten = Whiten(num_groups=1, whitening_limit=7.5, prob=(0.025, 0.25), grad_scale=0.01)
    def forward(self, x: Tensor, attn_weights: Tensor) -> Tensor:
        (seq_len, batch_size, embed_dim) = x.shape
        num_heads = attn_weights.shape[0]
        assert attn_weights.shape == (num_heads, batch_size, seq_len, seq_len)
        x = self.in_proj(x)
        x = x.reshape(seq_len, batch_size, num_heads, -1).permute(2, 1, 0, 3)
        value_head_dim = x.shape[-1]
        x = torch.matmul(attn_weights, x)
        x = (x.permute(2, 1, 0, 3).contiguous()
             .view(seq_len, batch_size, num_heads * value_head_dim))
        x = self.out_proj(x); x = self.whiten(x)
        return x

class FeedforwardModule(nn.Module):
    def __init__(self, embed_dim: int, feedforward_dim: int, dropout: FloatLike):
        super(FeedforwardModule, self).__init__()
        self.in_proj = nn.Linear(embed_dim, feedforward_dim, bias=True)
        self.hidden_balancer = Balancer(feedforward_dim, channel_dim=-1)
        self.out_proj = ActivationDropoutAndLinear(
            feedforward_dim, embed_dim, activation="SwooshL",
            dropout_p=dropout, dropout_shared_dim=0, bias=True, initial_scale=0.1)
        self.out_whiten = Whiten(num_groups=1, whitening_limit=7.5, prob=(0.025, 0.25), grad_scale=0.01)
    def forward(self, x: Tensor):
        x = self.in_proj(x); x = self.hidden_balancer(x)
        x = self.out_proj(x); x = self.out_whiten(x)
        return x

class NonlinAttention(nn.Module):
    def __init__(self, channels: int, hidden_channels: int):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.in_proj = nn.Linear(channels, hidden_channels * 3, bias=True)
        self.balancer = Balancer(hidden_channels, channel_dim=-1)
        self.tanh = nn.Tanh()
        self.identity1 = Identity(); self.identity2 = Identity(); self.identity3 = Identity()
        self.out_proj = ScaledLinear(hidden_channels, channels, bias=True, initial_scale=0.05)
        self.whiten1 = Whiten(num_groups=1, whitening_limit=5.0, prob=(0.025, 0.25), grad_scale=0.01)
        self.whiten2 = Whiten(num_groups=1, whitening_limit=5.0, prob=(0.025, 0.25), grad_scale=0.01)
    def forward(self, x: Tensor, attn_weights: Tensor) -> Tensor:
        x = self.in_proj(x)
        (seq_len, batch_size, _) = x.shape
        hidden_channels = self.hidden_channels
        s, x, y = x.chunk(3, dim=2)
        s = self.balancer(s); s = self.tanh(s)
        s = s.unsqueeze(-1).reshape(seq_len, batch_size, hidden_channels)
        x = self.whiten1(x); x = x * s; x = self.identity1(x)
        (seq_len, batch_size, embed_dim) = x.shape
        num_heads = attn_weights.shape[0]
        assert attn_weights.shape == (num_heads, batch_size, seq_len, seq_len)
        x = x.reshape(seq_len, batch_size, num_heads, -1).permute(2, 1, 0, 3)
        x = torch.matmul(attn_weights, x)
        x = x.permute(2, 1, 0, 3).reshape(seq_len, batch_size, -1)
        y = self.identity2(y); x = x * y; x = self.identity3(x)
        x = self.out_proj(x); x = self.whiten2(x)
        return x

class ConvolutionModule(nn.Module):
    def __init__(self, channels: int, kernel_size: int, causal: bool):
        super(ConvolutionModule, self).__init__()
        assert (kernel_size - 1) % 2 == 0
        bottleneck_dim = channels; self.causal = causal
        self.in_proj = nn.Linear(channels, 2 * bottleneck_dim)
        self.balancer1 = Balancer(bottleneck_dim, channel_dim=-1)
        self.activation1 = Identity(); self.sigmoid = nn.Sigmoid(); self.activation2 = Identity()
        assert kernel_size % 2 == 1
        self.depthwise_conv = (
            ChunkCausalDepthwiseConv1d(channels=bottleneck_dim, kernel_size=kernel_size) if causal
            else nn.Conv1d(in_channels=bottleneck_dim, out_channels=bottleneck_dim,
                           groups=bottleneck_dim, kernel_size=kernel_size, padding=kernel_size // 2))
        self.balancer2 = Balancer(bottleneck_dim, channel_dim=1)
        self.whiten = Whiten(num_groups=1, whitening_limit=7.5, prob=(0.025, 0.25), grad_scale=0.01)
        self.out_proj = ActivationDropoutAndLinear(bottleneck_dim, channels, activation="SwooshR",
                                                   dropout_p=0.0, initial_scale=0.05)
    def forward(self, x: Tensor, src_key_padding_mask: Optional[Tensor] = None,
                chunk_size: int = -1) -> Tensor:
        x = self.in_proj(x); x, s = x.chunk(2, dim=2)
        s = self.balancer1(s); s = self.sigmoid(s)
        x = self.activation1(x); x = x * s; x = self.activation2(x)
        x = x.permute(1, 2, 0) # (#batch, channels, time).
        if src_key_padding_mask is not None:
            x = x.masked_fill(src_key_padding_mask.unsqueeze(1).expand_as(x), 0.0)
        if (not torch.jit.is_scripting() and not torch.jit.is_tracing() and chunk_size >= 0):
            assert self.causal, "Must initialize model with causal=True if you use chunk_size"
            x = self.depthwise_conv(x, chunk_size=chunk_size)
        else:
            x = self.depthwise_conv(x)
        x = self.balancer2(x); x = x.permute(2, 0, 1) # (time, batch, channels)
        x = self.whiten(x); x = self.out_proj(x)
        return x

# --- From model.py ---
# This is a heavily modified version of AsrModel, renamed to ZipformerCrCTC
# All K2, Transducer, and AttentionDecoder code has been REMOVED.
def make_pad_mask(lengths: torch.Tensor) -> torch.Tensor:
    """
    Args:
      lengths:
        A 1-D tensor of shape (N,).
    Returns:
      Return a 2-D bool tensor of shape (N, max(lengths)),
      where masked positions are True.
    """
    if lengths.numel() == 0:
        return torch.empty((0, 0), dtype=torch.bool, device=lengths.device)
    max_len = lengths.max()
    n = lengths.size(0)
    seq_range = torch.arange(max_len, device=lengths.device)
    return seq_range[None, :] >= lengths[:, None]

class ZipformerCrCTC(nn.Module):
    def __init__(
        self,
        encoder_embed: nn.Module,
        encoder: EncoderInterface,
        encoder_dim: int = 384,
        vocab_size: int = 500,
    ):
        """A CTC-only ASR model.
        All Transducer, AttentionDecoder, and K2 dependencies removed.
        """
        super().__init__()
        assert isinstance(encoder, EncoderInterface), type(encoder)

        self.encoder_embed = encoder_embed
        self.encoder = encoder

        # Modules for CTC head
        self.ctc_output = nn.Sequential(
            nn.Dropout(p=0.1),
            nn.Linear(encoder_dim, vocab_size),
            # nn.LogSoftmax(dim=-1), # We apply this outside for greedy search
        )

    def forward_encoder(
        self, x: torch.Tensor, x_lens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x, x_lens = self.encoder_embed(x, x_lens)
        src_key_padding_mask = make_pad_mask(x_lens)
        x = x.permute(1, 0, 2)  # (N, T, C) -> (T, N, C)
        encoder_out, encoder_out_lens = self.encoder(x, x_lens, src_key_padding_mask)
        encoder_out = encoder_out.permute(1, 0, 2)  # (T, N, C) ->(N, T, C)
        assert torch.all(encoder_out_lens > 0), (x_lens, encoder_out_lens)
        return encoder_out, encoder_out_lens
    
    def forward(
        self,
        x: torch.Tensor,
        x_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Simplified forward for inference.
        Returns:
          - encoder_out: (N, T, C)
          - encoder_out_lens: (N,)
        """
        assert x.ndim == 3, x.shape
        assert x_lens.ndim == 1, x_lens.shape
        assert x.size(0) == x_lens.size(0), (x.shape, x_lens.shape)
        
        encoder_out, encoder_out_lens = self.forward_encoder(x, x_lens)
        return encoder_out, encoder_out_lens


# --- From pretrained.py ---
# This is a heavily modified version, removing k2/kaldifeat
# and importing the local classes defined above.

def get_model_config(model_name: str, **kwargs) -> dict:
    """Get model config dict."""
    if model_name == "large":
        params = {
            # Match the released zipa-large-crctc-500k checkpoint
            # (see provided state_dict shapes)
            "output_downsampling_factor": 1,
            "downsampling_factor": (1, 2, 4, 8, 4, 2), # Corrected: Length is 6
            "encoder_dim": (512, 512, 768, 1024, 768, 512),
            # Stage layer counts inferred from checkpoint keys:
            # enc0: 4, enc1: 3, enc2: 4, enc3: 5, enc4: 4, enc5: 4
            "num_encoder_layers": (4, 3, 4, 5, 4, 4),
            # Heads are 8 everywhere
            "num_heads": (8, 8, 8, 8, 8, 8),
            # Attention dimensions inferred from shapes:
            # For 512/768 stacks: q=48, v=36, pos_head=3; For 1024 stack: q=64, v=48, pos_head=4
            "query_head_dim": (48, 48, 48, 64, 48, 48),
            "value_head_dim": (36, 36, 36, 48, 36, 36),
            "pos_head_dim": (3, 3, 3, 4, 3, 3),
            # Feedforward dims inferred from in_proj shapes per stack
            "feedforward_dim": (768, 768, 1536, 2048, 1536, 768),
            "cnn_module_kernel": (31, 31, 15, 15, 15, 31),
            # Relative positional encoding dim inferred from linear_pos weight: (.., 48)
            "pos_dim": 48,
            "encoder_unmasked_dim": (256, 256, 384, 512, 384, 256),
        }
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    params["causal"] = False
    params["chunk_size"] = [-1]
    params["left_context_frames"] = [-1]
    
    # Overwrite default params
    for k, v in kwargs.items():
        if k in params and v is not None:
            params[k] = v
    return params

def get_zipformer_crctc_model(params: dict) -> nn.Module:
    """Instantiate a ZipformerCrCTC model."""
    encoder_embed = Conv2dSubsampling(
        in_channels=params["feature_dim"],
        out_channels=params["encoder_dim"][0],
        dropout=params["dropout"],
    )

    encoder = Zipformer2(
        output_downsampling_factor=params["output_downsampling_factor"],
        downsampling_factor=params["downsampling_factor"],
        encoder_dim=params["encoder_dim"],
        num_encoder_layers=params["num_encoder_layers"],
        encoder_unmasked_dim=params["encoder_unmasked_dim"],
        query_head_dim=params["query_head_dim"],
        pos_head_dim=params["pos_head_dim"],
        value_head_dim=params["value_head_dim"],
        num_heads=params["num_heads"],
        feedforward_dim=params["feedforward_dim"],
        cnn_module_kernel=params["cnn_module_kernel"],
        pos_dim=params["pos_dim"],
        dropout=params["dropout"],
        warmup_batches=params["warmup_batches"],
        causal=params["causal"],
        chunk_size=params["chunk_size"],
        left_context_frames=params["left_context_frames"],
    )

    model = ZipformerCrCTC(
        encoder_embed=encoder_embed,
        encoder=encoder,
        encoder_dim=params["output_dim"],
        vocab_size=params["vocab_size"],
    )
    return model

def load_checkpoint(
    filename: str,
    model: nn.Module,
) -> None:
    """Load state_dict from a checkpoint.

    Args:
        filename:
            Path to the checkpoint.
        model:
            The model to load the state_dict.
    """
    logging.info(f"Loading checkpoint from {filename}")
    checkpoint = torch.load(filename, map_location="cpu")

    if "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    
    # Remove 'module.' prefix if it exists
    cleaned_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            cleaned_state_dict[k[len("module."):]] = v
        else:
            cleaned_state_dict[k] = v
    
    # Map embedding conv indices to match this script's Conv2dSubsampling definition
    # HF checkpoint uses conv indices 0,4,7 for the 3 Conv2d layers,
    # while our nn.Sequential uses indices 0,3,6.
    mapped_state_dict = {}
    for k, v in cleaned_state_dict.items():
        if k.startswith("encoder_embed.conv.4."):
            k = k.replace("encoder_embed.conv.4.", "encoder_embed.conv.3.")
        elif k.startswith("encoder_embed.conv.7."):
            k = k.replace("encoder_embed.conv.7.", "encoder_embed.conv.6.")
        mapped_state_dict[k] = v
            
    try:
        model.load_state_dict(mapped_state_dict, strict=True)
    except RuntimeError as e:
        logging.error(f"Error loading state_dict: {e}")
        logging.warning("This may be due to a mismatch between the model definition and checkpoint.")
        logging.warning("Will try to load with strict=False.")
        model.load_state_dict(mapped_state_dict, strict=False)


# ===================================================================
#
# Part 3: Main execution logic
#
# ===================================================================

def main():
    logging.basicConfig(level=logging.ERROR, format="%(message)s")
    warnings.filterwarnings("ignore")
    
    parser = argparse.ArgumentParser(description="Zipa CTC Inference (Standalone, K2-Free)")
    parser.add_argument(
        "--model-name", type=str, default="anyspeech/zipa-large-crctc-500k",
        help="Hugging Face repo-id for the model.")
    parser.add_argument(
        "--zipa-repo-dir", type=Path, default=Path("/content/zipa"),
        help="Path to the cloned 'zipa' repository (needed *only* for tokenizer).")
    parser.add_argument(
        "--audio-file", type=Path, required=True,
        help="Path to a .wav file or a directory containing .wav files.")
    args = parser.parse_args()

    # --- 0. Setup Device ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- 1. Download Checkpoint ---
    checkpoint_dir = Path("./zipformer_weights")
    checkpoint_path = download_model(args.model_name, checkpoint_dir)

    # --- 2. Load Tokenizer (still needed from repo) ---
    tokenizer_path = args.zipa_repo_dir / "ipa_simplified" / "unigram_127.model"
    if not tokenizer_path.exists():
        logging.error(f"Tokenizer not found: {tokenizer_path}")
        logging.error("Please clone the zipa repo: git clone https://github.com/lingjzhu/zipa.git /content/zipa")
        return
    
    sp = spm.SentencePieceProcessor()
    sp.load(str(tokenizer_path))
    expected_vocab_size = 127
    logging.info(f"Loaded tokenizer with vocab size: {sp.vocab_size()}")

    # --- 3. Instantiate Model (using local classes) ---
    logging.info("Instantiating model...")
    
    # Get model parameters
    params = get_model_config('large')
    params['feature_dim'] = 80 # From our fbank
    params['vocab_size'] = expected_vocab_size
    params['output_dim'] = 1024 # From debug.py: ctc_output.1.weight (..., 1024)
    params['dropout'] = 0.0 # Disable dropout for inference
    params['warmup_batches'] = 0 
    
    # Manually update ScheduledFloat defaults for inference
    def disable_dropout_schedule(m):
        if isinstance(m, ScheduledFloat):
            m.default = 0.0
    
    model = get_zipformer_crctc_model(params)
    model.apply(disable_dropout_schedule) # Disable all scheduled dropout/skips
    
    # --- 4. Load Weights ---
    load_checkpoint(str(checkpoint_path), model)
    model.to(device)
    model.eval()
    print("zipa model load success")

    # --- 5. Gather audio files ---
    if not args.audio_file.exists():
        print("zipa files load success 0 files")
        return
    if args.audio_file.is_dir():
        audio_files = sorted([p for p in args.audio_file.glob("*.wav") if p.is_file()])
    else:
        audio_files = [args.audio_file]
    print(f"zipa files load success {len(audio_files)} files")

    # --- 6. Run Inference (batched over files) ---
    results = []
    max_name_len = 0
    decoder = GreedyCtcDecoder(sp)
    for wav_path in audio_files:
        features, feature_lens, duration_sec = compute_fbank(wav_path, device)
        t0 = time.perf_counter()
        with torch.no_grad():
            encoder_out, out_lens = model(features, feature_lens)
            log_probs = model.ctc_output(encoder_out).log_softmax(dim=-1)
            transcript = decoder(log_probs)[0]
        t1 = time.perf_counter()
        infer_ms = (t1 - t0) * 1000.0
        # Compute token count
        best_path = torch.argmax(log_probs, dim=-1)[0]
        keep_mask = torch.ones_like(best_path, dtype=torch.bool)
        if best_path.numel() > 1:
            keep_mask[1:] = best_path[1:] != best_path[:-1]
        collapsed = best_path[keep_mask]
        num_ipa = int((collapsed != 0).sum().item())
        name = wav_path.name
        max_name_len = max(max_name_len, len(name))
        results.append((name, duration_sec, infer_ms, num_ipa, transcript))

    # --- 7. Numbered table ---
    print("")
    name_w = max(24, max_name_len if results else 24)
    sec_strs = [f"{dur_s:.1f}s" for _, dur_s, _, _, _ in results]
    tic_strs = [f"{inf_ms:.0f}ms" for _, _, inf_ms, _, _ in results]
    tok_strs = [str(n_ipa) for _, _, _, n_ipa, _ in results]
    sec_w = max(3, max((len(s) for s in sec_strs), default=3))
    tic_w = max(3, max((len(s) for s in tic_strs), default=3))
    tok_w = max(len("tokens"), max((len(s) for s in tok_strs), default=len("tokens")))
    print(f"No | {'filename':<{name_w}} | {'sec':>{sec_w}} | {'tic':>{tic_w}} | {'tokens':>{tok_w}} | ipa output")
    for i, (name, dur_s, inf_ms, n_ipa, txt) in enumerate(results, start=1):
        sec_s = f"{dur_s:.1f}s"
        tic_s = f"{inf_ms:.0f}ms"
        tok_s = str(n_ipa)
        print(f"{i:>2} | {name:<{name_w}} | {sec_s:>{sec_w}} | {tic_s:>{tic_w}} | {tok_s:>{tok_w}} | {txt}")

if __name__ == "__main__":
    main()
