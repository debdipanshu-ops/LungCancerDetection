import tensorflow as tf
import numpy as np

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    Dense,
    GlobalAveragePooling2D,
    Dropout,
    Lambda,
    Reshape
)

IMG_WIDTH = 256
IMG_HEIGHT = 256


def window_partition(x, window_size):

    shape = tf.shape(x)

    batch_size = shape[0]
    height = shape[1]
    width = shape[2]
    channels = shape[3]

    patch_num_y = height // window_size
    patch_num_x = width // window_size

    x = tf.reshape(
        x,
        (
            batch_size,
            patch_num_y,
            window_size,
            patch_num_x,
            window_size,
            channels,
        ),
    )

    x = tf.transpose(
        x,
        (0, 1, 3, 2, 4, 5)
    )

    windows = tf.reshape(
        x,
        (
            batch_size * patch_num_y * patch_num_x,
            window_size,
            window_size,
            channels,
        ),
    )

    return windows


def window_reverse(
    windows,
    window_size,
    height,
    width,
    channels
):

    patch_num_y = height // window_size
    patch_num_x = width // window_size

    original_batch_size = (
        tf.shape(windows)[0]
        //
        (patch_num_y * patch_num_x)
    )

    x = tf.reshape(
        windows,
        (
            original_batch_size,
            patch_num_y,
            patch_num_x,
            window_size,
            window_size,
            channels,
        ),
    )

    x = tf.transpose(
        x,
        (0, 1, 3, 2, 4, 5)
    )

    x = tf.reshape(
        x,
        (
            original_batch_size,
            height,
            width,
            channels,
        ),
    )

    return x
class WindowAttention(tf.keras.layers.Layer):

    def __init__(
        self,
        dim,
        window_size,
        num_heads,
        qkv_bias=True,
        dropout_rate=0.0,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads

        self.scale = (
            dim // num_heads
        ) ** -0.5

        self.qkv = Dense(
            dim * 3,
            use_bias=qkv_bias
        )

        self.dropout = Dropout(
            dropout_rate
        )

        self.proj = Dense(dim)

        coords_h = np.arange(
            self.window_size
        )

        coords_w = np.arange(
            self.window_size
        )

        coords_matrix = np.meshgrid(
            coords_h,
            coords_w,
            indexing="ij"
        )

        coords = np.stack(
            coords_matrix
        )

        coords_flatten = coords.reshape(
            2,
            -1
        )

        relative_coords = (
            coords_flatten[:, :, None]
            -
            coords_flatten[:, None, :]
        )

        relative_coords = relative_coords.transpose(
            [1, 2, 0]
        )

        relative_coords[:, :, 0] += (
            self.window_size - 1
        )

        relative_coords[:, :, 1] += (
            self.window_size - 1
        )

        relative_coords[:, :, 0] *= (
            2 * self.window_size - 1
        )

        self.relative_position_index = tf.constant(
            relative_coords.sum(-1),
            dtype=tf.int64
        )

    def build(self, input_shape):

        self.relative_position_bias_table = (
            self.add_weight(
                name="relative_position_bias_table",
                shape=(
                    (
                        2 * self.window_size - 1
                    )
                    *
                    (
                        2 * self.window_size - 1
                    ),
                    self.num_heads,
                ),
                initializer=tf.keras.initializers.TruncatedNormal(
                    stddev=0.02
                ),
                trainable=True,
            )
        )

        super().build(input_shape)

    def call(self, x):

        batch_size = tf.shape(x)[0]

        N = tf.shape(x)[1]

        C = tf.shape(x)[2]

        qkv = self.qkv(x)

        qkv = tf.reshape(
            qkv,
            (
                batch_size,
                N,
                3,
                self.num_heads,
                C // self.num_heads
            )
        )

        qkv = tf.transpose(
            qkv,
            (2, 0, 3, 1, 4)
        )

        q = qkv[0]
        k = qkv[1]
        v = qkv[2]

        q = q * self.scale

        attn = q @ tf.transpose(
            k,
            (0, 1, 3, 2)
        )

        relative_position_bias = tf.gather(
            self.relative_position_bias_table,
            self.relative_position_index,
            axis=0,
        )

        relative_position_bias = tf.reshape(
            relative_position_bias,
            (
                self.window_size
                *
                self.window_size,
                self.window_size
                *
                self.window_size,
                -1,
            ),
        )

        relative_position_bias = tf.transpose(
            relative_position_bias,
            (2, 0, 1)
        )

        attn = (
            attn
            +
            tf.expand_dims(
                relative_position_bias,
                axis=0
            )
        )

        attn = tf.nn.softmax(
            attn,
            axis=-1
        )

        attn = self.dropout(attn)

        x = tf.transpose(
            attn @ v,
            perm=(0, 2, 1, 3)
        )

        x = tf.reshape(
            x,
            (
                batch_size,
                N,
                C
            )
        )

        x = self.proj(x)

        x = self.dropout(x)

        return x
class SwinTransformerBlock(tf.keras.layers.Layer):

    def __init__(
        self,
        dim,
        num_patch,
        num_heads,
        window_size=7,
        shift_size=0,
        mlp_ratio=4.0,
        qkv_bias=True,
        dropout_rate=0.0,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.dim = dim
        self.num_patch = num_patch
        self.num_heads = num_heads

        self.window_size = window_size
        self.shift_size = shift_size

        self.mlp_ratio = mlp_ratio

        self.norm1 = tf.keras.layers.LayerNormalization(
            epsilon=1e-5
        )

        self.attn = WindowAttention(
            dim,
            window_size=self.window_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            dropout_rate=dropout_rate,
        )

        self.drop_path = tf.keras.layers.Dropout(
            dropout_rate
        )

        self.norm2 = tf.keras.layers.LayerNormalization(
            epsilon=1e-5
        )

        self.mlp = tf.keras.Sequential(
            [
                Dense(int(dim * mlp_ratio)),
                tf.keras.layers.Activation("gelu"),
                Dropout(dropout_rate),
                Dense(dim),
                Dropout(dropout_rate),
            ]
        )

        if min(self.num_patch) < self.window_size:

            self.shift_size = 0

            self.window_size = min(
                self.num_patch
            )

    def build(self, input_shape):

        if self.shift_size > 0:

            H, W = self.num_patch

            h_slices = (
                (0, -self.window_size),
                (-self.window_size, -self.shift_size),
                (-self.shift_size, None),
            )

            w_slices = (
                (0, -self.window_size),
                (-self.window_size, -self.shift_size),
                (-self.shift_size, None),
            )

            mask_array = np.zeros(
                (
                    1,
                    H,
                    W,
                    1
                )
            )

            count = 0

            for h in h_slices:

                for w in w_slices:

                    mask_array[
                        :,
                        h[0]:h[1],
                        w[0]:w[1],
                        :
                    ] = count

                    count += 1

            mask_array = tf.convert_to_tensor(
                mask_array
            )

            mask_windows = window_partition(
                mask_array,
                self.window_size
            )

            mask_windows = tf.reshape(
                mask_windows,
                [
                    -1,
                    self.window_size
                    *
                    self.window_size
                ]
            )

            attn_mask = (
                tf.expand_dims(
                    mask_windows,
                    1
                )
                -
                tf.expand_dims(
                    mask_windows,
                    2
                )
            )

            attn_mask = tf.where(
                attn_mask != 0,
                -100.0,
                0.0
            )

            self.attn_mask = tf.constant(
                attn_mask
            )

        else:

            self.attn_mask = None

        super().build(input_shape)

    def call(self, x):

        H, W = self.num_patch

        batch_size = tf.shape(x)[0]

        C = tf.shape(x)[2]

        shortcut = x

        x = self.norm1(x)

        x = tf.reshape(
            x,
            (
                batch_size,
                H,
                W,
                C
            )
        )

        if self.shift_size > 0:

            shifted_x = tf.roll(
                x,
                shift=[
                    -self.shift_size,
                    -self.shift_size
                ],
                axis=[1, 2]
            )

        else:

            shifted_x = x

        x_windows = window_partition(
            shifted_x,
            self.window_size
        )

        x_windows = tf.reshape(
            x_windows,
            (
                tf.shape(
                    x_windows
                )[0],
                self.window_size
                *
                self.window_size,
                C
            )
        )

        attn_windows = self.attn(
            x_windows
        )

        attn_windows = tf.reshape(
            attn_windows,
            (
                tf.shape(
                    attn_windows
                )[0],
                self.window_size,
                self.window_size,
                C
            )
        )

        shifted_x = window_reverse(
            attn_windows,
            self.window_size,
            H,
            W,
            C
        )

        if self.shift_size > 0:

            x = tf.roll(
                shifted_x,
                shift=[
                    self.shift_size,
                    self.shift_size
                ],
                axis=[1, 2]
            )

        else:

            x = shifted_x

        x = tf.reshape(
            x,
            (
                batch_size,
                H * W,
                C
            )
        )

        x = shortcut + self.drop_path(
            x
        )

        x = (
            x
            +
            self.drop_path(
                self.mlp(
                    self.norm2(x)
                )
            )
        )

        return x
class ConvNeXtBlock(tf.keras.layers.Layer):

    def __init__(
        self,
        dim,
        drop_path=0.0,
        layer_scale_init_value=1e-6,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.dim = dim

        self.layer_scale_init_value = (
            layer_scale_init_value
        )

        self.dwconv = (
            tf.keras.layers.DepthwiseConv2D(
                kernel_size=7,
                padding="same"
            )
        )

        self.norm = (
            tf.keras.layers.LayerNormalization(
                epsilon=1e-6
            )
        )

        self.pwconv1 = Dense(
            4 * dim
        )

        self.act = tf.keras.layers.Activation(
            "gelu"
        )

        self.pwconv2 = Dense(
            dim
        )

        if drop_path > 0.0:

            self.drop_path = (
                tf.keras.layers.Dropout(
                    drop_path
                )
            )

        else:

            self.drop_path = None

    def build(self, input_shape):

        if (
            self.layer_scale_init_value
            > 0
        ):

            self.gamma = self.add_weight(
                name="gamma",
                shape=(self.dim,),
                initializer=
                tf.keras.initializers.Constant(
                    self.layer_scale_init_value
                ),
                trainable=True,
            )

        else:

            self.gamma = None

        super().build(input_shape)

    def call(self, x):

        shortcut = x

        x = self.dwconv(x)

        x = self.norm(x)

        x = self.pwconv1(x)

        x = self.act(x)

        x = self.pwconv2(x)

        if self.gamma is not None:

            gamma = tf.cast(
                self.gamma,
                x.dtype
            )

            x = gamma * x

        if self.drop_path is not None:

            x = self.drop_path(x)

        x = shortcut + x

        return x

    def get_config(self):

        config = super().get_config()

        config.update(
            {
                "dim": self.dim,
                "layer_scale_init_value":
                self.layer_scale_init_value,
            }
        )

        return config
def build_hybrid_swin_convnext(
    input_shape,
    num_classes
):

    print(
        "Building Hybrid Swin-ConvNeXt model..."
    )

    inputs = Input(
        shape=input_shape
    )

    # ======================
    # STEM
    # ======================

    x = Conv2D(
        96,
        kernel_size=4,
        strides=4
    )(inputs)

    x = tf.keras.layers.LayerNormalization(
        epsilon=1e-6
    )(x)

    x = ConvNeXtBlock(
        dim=96
    )(x)

    x = ConvNeXtBlock(
        dim=96
    )(x)

    # ======================
    # SWIN STAGE 1
    # ======================

    x = Reshape(
        (
            (IMG_WIDTH // 4)
            *
            (IMG_HEIGHT // 4),
            96
        )
    )(x)

    x = SwinTransformerBlock(
        dim=96,
        num_patch=(
            IMG_WIDTH // 4,
            IMG_HEIGHT // 4
        ),
        num_heads=3,
        window_size=8,
        shift_size=0
    )(x)

    x = SwinTransformerBlock(
        dim=96,
        num_patch=(
            IMG_WIDTH // 4,
            IMG_HEIGHT // 4
        ),
        num_heads=3,
        window_size=8,
        shift_size=4
    )(x)

    x = Reshape(
        (
            IMG_WIDTH // 4,
            IMG_HEIGHT // 4,
            96
        )
    )(x)

    # ======================
    # DOWNSAMPLE
    # ======================

    x = tf.keras.layers.LayerNormalization(
        epsilon=1e-6
    )(x)

    x = Conv2D(
        192,
        kernel_size=2,
        strides=2,
        name="downsample"
    )(x)

    # ======================
    # SWIN STAGE 2
    # ======================

    x = Reshape(
        (
            (IMG_WIDTH // 8)
            *
            (IMG_HEIGHT // 8),
            192
        )
    )(x)

    x = SwinTransformerBlock(
        dim=192,
        num_patch=(
            IMG_WIDTH // 8,
            IMG_HEIGHT // 8
        ),
        num_heads=6,
        window_size=8,
        shift_size=0
    )(x)

    x = SwinTransformerBlock(
        dim=192,
        num_patch=(
            IMG_WIDTH // 8,
            IMG_HEIGHT // 8
        ),
        num_heads=6,
        window_size=8,
        shift_size=4
    )(x)

    x = Reshape(
        (
            IMG_WIDTH // 8,
            IMG_HEIGHT // 8,
            192
        )
    )(x)

    # ======================
    # HEAD
    # ======================

    x = GlobalAveragePooling2D()(x)

    x = Dense(
        1024,
        activation="relu"
    )(x)

    x = Dropout(
        0.5
    )(x)

    outputs = Dense(
        num_classes,
        activation="softmax",
        dtype="float32"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs
    )

    return model