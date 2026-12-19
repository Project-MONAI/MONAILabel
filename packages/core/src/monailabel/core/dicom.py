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

"""DICOM source connections, searches and import selections."""

from datetime import date
from typing import Literal, Self

from pydantic import Field, model_validator

from monailabel.core.models import Contract, Record


class DicomConnection(Record):
    project_id: str
    name: str
    url: str
    authentication: Literal["none", "basic", "bearer"] = "none"
    credential_id: str | None = None


class DicomFilters(Contract):
    shortlist: int | None = Field(default=None, ge=1, le=1000)
    modality: str = Field(default="", max_length=16, pattern=r"^[A-Z0-9]*$")
    date_from: date | None = None
    date_to: date | None = None
    patient_id: str = Field(default="", max_length=128)
    patient_name: str = Field(default="", max_length=128)
    study_description: str = Field(default="", max_length=128)
    series_description: str = Field(default="", max_length=128)
    accession_number: str = Field(default="", max_length=128)
    study_uid: str = Field(default="", max_length=64, pattern=r"^(?:[0-9]+(?:\.[0-9]+)*)?$")
    series_uid: str = Field(default="", max_length=64, pattern=r"^(?:[0-9]+(?:\.[0-9]+)*)?$")
    import_status: Literal["new", "all", "imported"] = "new"

    @model_validator(mode="after")
    def date_order(self) -> Self:
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("The start date must be on or before the end date.")
        return self


class DicomSeriesRef(Contract):
    study_uid: str = Field(min_length=1, max_length=64, pattern=r"^[0-9]+(?:\.[0-9]+)*$")
    series_uid: str = Field(min_length=1, max_length=64, pattern=r"^[0-9]+(?:\.[0-9]+)*$")


class RemoteDicomSeries(DicomSeriesRef):
    patient_id: str = ""
    patient_name: str = ""
    study_date: str = ""
    study_description: str = ""
    series_description: str = ""
    accession_number: str = ""
    modality: str = ""
    instance_count: int | None = None
    imported_asset_id: str | None = None
    unsupported_reason: str | None = None


class DicomSearch(Contract):
    excluded: dict[str, int] = Field(default_factory=dict)
    items: list[RemoteDicomSeries]
    truncated: bool = False
    limit: int = 1000


class DicomImportSelection(Contract):
    series: list[DicomSeriesRef] = Field(min_length=1, max_length=1000)
