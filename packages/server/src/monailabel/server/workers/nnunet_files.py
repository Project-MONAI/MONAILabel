# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exact shapes of the nnU-Net files a worker returns.

nnU-Net imports the network class and layer types that a plan names and looks up its
readers, normalisers and resamplers by name. A plan from a worker may therefore name
only what this application's own planner produces; any other field or value is refused.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

Count = Annotated[int, Field(ge=1, le=65536)]
Size = Annotated[int, Field(ge=1, le=8192)]
Extent = Annotated[int, Field(ge=1, le=1_000_000)]
Axes = Annotated[list[Annotated[int, Field(ge=0, le=2)]], Field(min_length=3, max_length=3)]
Stage = Literal["2d", "3d_fullres", "3d_lowres", "3d_cascade_fullres"]


class Exact(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Intensity(Exact):
    max: float
    mean: float
    median: float
    min: float
    percentile_00_5: float
    percentile_99_5: float
    std: float


Channels = Annotated[
    dict[Annotated[str, Field(pattern=r"^[0-9]{1,3}$")], Intensity], Field(max_length=16)
]


class Resampling(Exact):
    is_seg: bool
    order: int = Field(ge=0, le=5)
    order_z: int = Field(ge=0, le=5)
    force_separate_z: bool | None


class Normalization(Exact):
    eps: float
    affine: bool


class Activation(Exact):
    inplace: bool


class Network(Exact):
    n_stages: int = Field(ge=1, le=16)
    features_per_stage: list[Size] = Field(max_length=16)
    conv_op: Literal["torch.nn.modules.conv.Conv2d", "torch.nn.modules.conv.Conv3d"]
    kernel_sizes: list[Annotated[list[Size], Field(max_length=3)]] = Field(max_length=16)
    strides: list[Annotated[list[Size], Field(max_length=3)]] = Field(max_length=16)
    n_blocks_per_stage: list[Size] = Field(max_length=16)
    n_conv_per_stage_decoder: list[Size] = Field(max_length=16)
    conv_bias: bool
    norm_op: Literal[
        "torch.nn.modules.instancenorm.InstanceNorm2d",
        "torch.nn.modules.instancenorm.InstanceNorm3d",
    ]
    norm_op_kwargs: Normalization
    dropout_op: None
    dropout_op_kwargs: None
    nonlin: Literal["torch.nn.LeakyReLU"]
    nonlin_kwargs: Activation


class Architecture(Exact):
    network_class_name: Literal[
        "dynamic_network_architectures.architectures.unet.ResidualEncoderUNet"
    ]
    arch_kwargs: Network
    # The fields nnU-Net imports by name; each is limited to the layer types above.
    requires_import: list[Literal["conv_op", "norm_op", "dropout_op", "nonlin"]] = Field(
        alias="_kw_requires_import", max_length=4
    )


class Configuration(Exact):
    data_identifier: str = Field(pattern=r"^nnUNetPlans_[0-9a-z_]{1,40}$")
    preprocessor_name: Literal["DefaultPreprocessor"]
    batch_size: Count
    patch_size: list[Extent] = Field(min_length=2, max_length=3)
    median_image_size_in_voxels: list[float] = Field(min_length=2, max_length=3)
    spacing: list[float] = Field(min_length=2, max_length=3)
    normalization_schemes: list[
        Literal[
            "CTNormalization",
            "ZScoreNormalization",
            "NoNormalization",
            "RescaleTo01Normalization",
            "RGBTo01Normalization",
        ]
    ] = Field(max_length=16)
    use_mask_for_norm: list[bool] = Field(max_length=16)
    resampling_fn_data: Literal["resample_data_or_seg_to_shape"]
    resampling_fn_seg: Literal["resample_data_or_seg_to_shape"]
    resampling_fn_probabilities: Literal["resample_data_or_seg_to_shape"]
    resampling_fn_data_kwargs: Resampling
    resampling_fn_seg_kwargs: Resampling
    resampling_fn_probabilities_kwargs: Resampling
    architecture: Architecture
    batch_dice: bool
    next_stage: Stage | None = None


class Cascade(Exact):
    """The second stage of a cascade takes everything else from the configuration it names."""

    inherits_from: Stage
    previous_stage: Stage


class Plans(Exact):
    dataset_name: Literal["Dataset001_MONAILabel"]
    plans_name: Literal["nnUNetPlans"]
    original_median_spacing_after_transp: list[float] = Field(min_length=3, max_length=3)
    original_median_shape_after_transp: list[Extent] = Field(min_length=3, max_length=3)
    image_reader_writer: Literal["NibabelIOWithReorient"]
    transpose_forward: Axes
    transpose_backward: Axes
    configurations: dict[Stage, Configuration | Cascade]
    experiment_planner_used: Literal["nnUNetPlannerResEncL"]
    label_manager: Literal["LabelManager"]
    foreground_intensity_properties_per_channel: Channels


class Fingerprint(Exact):
    foreground_intensity_properties_per_channel: Channels
    median_relative_size_after_cropping: float
    shapes_after_crop: list[Annotated[list[Extent], Field(min_length=3, max_length=3)]]
    spacings: list[Annotated[list[float], Field(min_length=3, max_length=3)]]


def dataset(label_ids: list[int], modality: JsonValue, cases: int) -> dict[str, JsonValue]:
    """The only dataset description a run on these inputs can produce."""
    labels: dict[str, JsonValue] = {"background": 0}
    for index, identifier in enumerate(label_ids[1:], 1):
        labels[f"project_{identifier}"] = index
    return {
        "channel_names": {"0": modality},
        "labels": labels | {"ignore": len(label_ids)},
        "numTraining": cases,
        "file_ending": ".nii.gz",
        "overwrite_image_reader_writer": "NibabelIOWithReorient",
    }
