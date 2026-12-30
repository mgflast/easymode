"""The IsoNet2 'unet-medium' network (IsoNet/models/unet.py, filter_base 32, depth 4, add_last), layer for layer.

Published weights are converted from an IsoNet2 checkpoint with the contrast inversion that IsoNet2 needs already
folded in (first and last convolution negated), so input and output are normal tomograms: dark density, light background."""
import tensorflow as tf
from tensorflow.keras import layers, Model

FILTERS = [32, 64, 128, 256, 320]


def _conv_block(x, filters, n_conv, name, kernel=3, stride=1):
    for i in range(n_conv):
        x = layers.Conv3D(filters, kernel if i == 0 else 3, strides=stride if i == 0 else 1, use_bias=False,
                          padding='same' if stride == 1 else 'valid', name=f'{name}_conv{i}')(x)
        x = layers.BatchNormalization(epsilon=1e-5, momentum=0.9, name=f'{name}_bn{i}')(x)
        x = layers.LeakyReLU(0.01, name=f'{name}_act{i}')(x)
    return x


def create():
    depth = len(FILTERS) - 1
    inputs = layers.Input((None, None, None, 1))
    x = layers.Conv3D(FILTERS[0], 3, padding='same', name='first')(inputs)
    skips = []
    for n in range(depth):
        x = _conv_block(x, FILTERS[n], 3, f'enc{n}')
        skips.append(x)
        x = _conv_block(x, FILTERS[n + 1], 1, f'down{n}', kernel=2, stride=2)
    x = _conv_block(x, FILTERS[depth], 2, 'bottleneck')
    for n in reversed(range(depth)):
        x = layers.Conv3DTranspose(FILTERS[n], 2, strides=2, padding='valid', name=f'up{n}')(x)
        x = layers.Concatenate(name=f'cat{n}')([skips[n], x])
        x = layers.LeakyReLU(0.01, name=f'up{n}_act')(x)      # after the concatenation, as in IsoNet2
        x = _conv_block(x, FILTERS[n], 3, f'dec{n}')
    x = layers.Conv3D(1, 3, padding='same', name='final')(x)
    return Model(inputs, layers.Add(name='output')([inputs, x]), name='isonet2_unet_medium')
