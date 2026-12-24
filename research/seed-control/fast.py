"""Equivalent separated kernel evaluation for the published unpadded CNN."""

from types import MethodType

import torch
import torch.nn.functional as F
from openretina.modules.layers.convolutions import compute_temporal_kernel


def separated(layer, x):
    batch, inputs, frames, _, _ = x.shape
    outputs = layer.out_channels
    temporal = compute_temporal_kernel(layer._log_speed_default, layer.sin_weights, layer.cos_weights,
                                       layer.temporal_kernel_size, layer.subsampling_factor)
    spatial = layer.weight_spatial.squeeze(2).transpose(0, 1).reshape(
        inputs * outputs, 1, layer.spatial_kernel_size, layer.spatial_kernel_size2)
    maps = F.conv2d(x.transpose(1, 2).flatten(0, 1), spatial, groups=inputs)
    height, width = maps.shape[-2:]
    maps = maps.reshape(batch, frames, inputs, outputs, height, width)
    maps = maps.permute(0, 4, 5, 3, 2, 1).reshape(batch * height * width, outputs * inputs, frames)
    values = F.conv1d(maps, temporal[..., 0, 0], bias=layer.bias, groups=outputs)
    return values.reshape(batch, height, width, outputs, -1).permute(0, 3, 4, 1, 2).contiguous()


def accelerate(model):
    for block in model.core.features:
        convolution = block.conv
        if convolution.padding not in (0, [0, 0, 0], (0, 0, 0)) or convolution.stride != 1:
            raise ValueError("Expected unit stride and zero padding")
        convolution.forward = MethodType(separated, convolution)


if __name__ == "__main__":
    import argparse
    import time

    from train import load_shipped

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "mps"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(17)
    model = load_shipped("cnn")
    for block, shape in zip(model.core.features, ((3, 2, 50, 18, 16), (3, 16, 30, 8, 6))):
        layer = block.conv.double()
        x = torch.randn(shape, dtype=torch.float64, requires_grad=True)
        params = (x, *layer.parameters())
        dense, split = layer(x), separated(layer, x)
        torch.testing.assert_close(split, dense, atol=1e-10, rtol=1e-9)
        trial = torch.randn_like(dense)
        for a, b in zip(torch.autograd.grad((dense * trial).sum(), params),
                        torch.autograd.grad((split * trial).sum(), params)):
            torch.testing.assert_close(a, b, atol=1e-8, rtol=1e-8)
    print("Forward and backward match on CPU in float64", flush=True)
    if args.verify_only:
        raise SystemExit(0)
    model = model.float().to(args.device)
    x = torch.randn(128, 2, 50, 18, 16, device=args.device)
    reference = [block.conv.forward for block in model.core.features]
    for mode, replacement in (("separated", separated), ("stock", None)):
        for block, forward in zip(model.core.features, reference):
            block.conv.forward = MethodType(replacement, block.conv) if replacement else forward
        key = model.readout.readout_keys()[0]
        for iteration in range(3):
            began = time.monotonic()
            model.zero_grad(set_to_none=True)
            model(x, key).mean().backward()
            if args.device == "mps":
                torch.mps.synchronize()
            print(mode, iteration, round(time.monotonic() - began, 3), flush=True)
