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

"""Encode a reviewed source-grid mask as binary DICOM Segmentation Storage."""

import io
from collections.abc import Sequence
from typing import Literal

import highdicom as hd
import numpy as np
import pydicom
from numpy.typing import NDArray
from pydicom.sr.codedict import codes
from pydicom.sr.coding import Code
from pydicom.uid import generate_uid

from monailabel.core import __version__
from monailabel.core.errors import DomainError
from monailabel.core.geometry import label_counts
from monailabel.core.models import DicomSeries, Label

Method = Literal["MANUAL", "SEMIAUTOMATIC"]


def encode_seg(
    source: DicomSeries,
    headers: Sequence[pydicom.Dataset],
    mask: NDArray[np.uint8],
    labels: Sequence[Label],
    method: Method,
) -> bytes:
    if source.derived_from_nifti or not headers or len(headers) != len(source.instance_uids):
        raise DomainError("Choose an imported CT or MR series with original DICOM instances.")
    for item, uid in zip(headers, source.instance_uids, strict=True):
        if (
            item.get("SOPInstanceUID") != uid
            or item.get("SeriesInstanceUID") != source.series_uid
            or item.get("StudyInstanceUID") != source.study_uid
            or item.get("FrameOfReferenceUID") != source.frame_of_reference_uid
            or item.get("Modality") not in ("CT", "MR")
            or mask.shape != (item.get("Columns"), item.get("Rows"), len(headers))
        ):
            raise DomainError("The mask does not match the original DICOM slices.")
    present = [int(i) for i in np.flatnonzero(label_counts(mask)) if i]
    if not present:
        raise DomainError("A DICOM segmentation needs at least one nonempty structure.")
    if mask.size * len(present) > 512 * 1024**2:
        raise DomainError("The expanded DICOM segmentation exceeds the export size limit.")
    by_id = {label.id: label for label in labels}
    mapping = np.zeros(256, dtype=np.uint8)
    descriptions = []
    for number, label_id in enumerate(present, 1):
        label = by_id.get(label_id)
        if not label or len(label.name) > 64 or "\\" in label.name or not label.name.isprintable():
            raise DomainError(
                "Each segment needs a printable label of up to 64 characters without backslashes."
            )
        mapping[label_id] = number
        descriptions.append(
            hd.seg.SegmentDescription(
                segment_number=number,
                segment_label=label.name,
                segmented_property_category=Code("STRUCTURE", "99MONAI", "Project structure"),
                segmented_property_type=Code(f"L{label_id}", "99MONAI", label.name),
                algorithm_type=method,
                algorithm_identification=hd.AlgorithmIdentificationSequence(
                    name="MONAI Label", family=codes.DCM.Segmentation, version=__version__
                )
                if method == "SEMIAUTOMATIC"
                else None,
                display_color=hd.color.CIELabColor.from_rgb(
                    *bytes.fromhex(label.color.lstrip("#"))
                ),
            )
        )
    try:
        # The importer stores I,J,K. DICOM frames use slice,row,column.
        result = hd.seg.Segmentation(
            source_images=headers,
            pixel_array=mapping[mask.transpose(2, 1, 0)],
            segmentation_type="BINARY",
            segment_descriptions=descriptions,
            series_instance_uid=generate_uid(),
            series_number=900,
            sop_instance_uid=generate_uid(),
            instance_number=1,
            manufacturer="MONAI",
            manufacturer_model_name="MONAI Label",
            software_versions=__version__,
            device_serial_number="MONAILABEL",
            omit_empty_frames=False,
            content_label="SEGMENTATION",
        )
        result.SpecificCharacterSet = "ISO_IR 192"
        stream = io.BytesIO()
        result.save_as(stream, enforce_file_format=True)
        return stream.getvalue()
    except (ValueError, AttributeError, KeyError, TypeError, RuntimeError, IndexError):
        raise DomainError("These source headers cannot be encoded as DICOM SEG.") from None
