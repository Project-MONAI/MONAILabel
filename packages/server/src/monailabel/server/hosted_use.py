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

"""A count of the images sent to hosted models.

The count is kept by project, label, purpose, model and receiving host. It names no case,
job or person, so it stays true after the samples and jobs it counted are deleted.
"""

import hashlib
import json
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from typing import Protocol

import httpx

from monailabel.core.errors import DomainError, NotFound
from monailabel.core.first_annotation import SliceLocation
from monailabel.core.label_agent import HostedUse, Purpose
from monailabel.core.models import (
    ClassificationObject,
    Job,
    Label,
    ModelRecord,
    ObjectClassification,
)
from monailabel.core.ports import Classifier, Image, LabelLocator, Prediction, Segmenter
from monailabel.providers.remote import headers, parse_config
from monailabel.server.jobs import running_job
from monailabel.server.storage import Session, Store


class HostedLedger:
    def __init__(self, store: Store, credentials: Callable[[str, str], str] | None = None):
        self.store, self.credentials = store, credentials

    def ready(self, model: ModelRecord, *, named: bool = False) -> bool:
        """Whether an adapter would send a request for this model at all.

        An adapter refuses a model without a valid address or key before it contacts
        anything. Such a call sends nothing and is not counted.
        """
        try:
            config = parse_config(model)
            headers(config, model, self.credentials)
        except DomainError:
            return False
        return bool(config.model) or not named

    def sending(
        self,
        model: ModelRecord,
        purpose: Purpose,
        images: int = 1,
        label_ids: Iterable[int] = (),
    ) -> None:
        """Count images that are about to leave for a hosted model.

        Called before the request, so a request that fails or is cut off stays counted.
        It raises when the count cannot be kept: an image that is not counted does not
        leave.
        """
        config = parse_config(model)
        project = str(model.project_id or "")
        labels = sorted({i for i in label_ids if i})
        destination = httpx.URL(config.url).host
        with self.store.transaction() as session:
            connection = session.connection
            # These rows carry no project column, so the tombstone check of an ordinary
            # write does not see them. Nothing is sent for a project that is gone.
            if (
                connection.execute(
                    "SELECT 1 FROM deleted_resources WHERE kind='Project' AND id=?", (project,)
                ).fetchone()
                or not connection.execute(
                    "SELECT 1 FROM records WHERE kind='Project' AND id=?", (project,)
                ).fetchone()
            ):
                raise NotFound("Project", project)
            kind = ""
            if identifier := running_job():
                try:
                    kind = session.get(Job, identifier).kind
                except NotFound:
                    kind = ""
            key = json.dumps([project, labels, purpose, kind, model.id, destination])
            row = hashlib.sha256(key.encode()).hexdigest()[:32]
            now = datetime.now(UTC)
            try:
                saved = session.get(HostedUse, row)
            except NotFound:
                session.insert(
                    HostedUse(
                        id=row,
                        project=project,
                        label_ids=labels,
                        purpose=purpose,
                        job_kind=kind,
                        model_id=model.id,
                        model=model.name,
                        model_ref=str(config.model or ""),
                        destination=destination,
                        images=images,
                        requests=1,
                        last_at=now,
                    )
                )
                return
            session.update(
                saved.model_copy(
                    update={
                        "model": model.name,
                        "model_ref": str(config.model or ""),
                        "images": saved.images + images,
                        "requests": saved.requests + 1,
                        "last_at": now,
                    }
                )
            )

    @staticmethod
    def of(session: Session, project_id: str) -> list[HostedUse]:
        rows = session.connection.execute(
            "SELECT data FROM records WHERE kind='HostedUse' "
            "AND json_extract(data,'$.project')=? ORDER BY created_at,id",
            (project_id,),
        )
        return [HostedUse.model_validate_json(row[0]) for row in rows]


class CountedSegmenter:
    """A hosted segmenter whose every image is counted before it leaves."""

    def __init__(
        self,
        inner: Segmenter,
        ledger: HostedLedger,
        *,
        pictures: bool = True,
        named: bool = False,
    ):
        self.inner, self.ledger = inner, ledger
        # A service that takes pictures refuses a volume before it sends anything, and a
        # vision service refuses a model without a name.
        self.pictures, self.named = pictures, named

    def predict(
        self, image: Image, labels: list[Label], prompt: str, model: ModelRecord
    ) -> Prediction:
        picture = image.ndim == 3 and image.shape[-1] in {1, 3}
        if self.ledger.ready(model, named=self.named) and (picture or not self.pictures):
            self.ledger.sending(model, "annotate", 1, [label.id for label in labels])
        return self.inner.predict(image, labels, prompt, model)


class CountedClassifier:
    """A hosted classifier: each request carries the image and the same image outlined."""

    IMAGES = 2

    def __init__(self, inner: Classifier, ledger: HostedLedger):
        self.inner, self.ledger = inner, ledger

    def classify(
        self,
        image: Image,
        objects: list[ClassificationObject],
        categories: list[str],
        prompt: str,
        model: ModelRecord,
    ) -> list[ObjectClassification]:
        if self.ledger.ready(model, named=True):
            self.ledger.sending(model, "classify", self.IMAGES)
        return self.inner.classify(image, objects, categories, prompt, model)


class Looks[V, R](Protocol):
    def review(self, view: V, label: Label, prompt: str, model: ModelRecord) -> R: ...


class CountedLook[V, R]:
    """A hosted model that is shown one picture of one label and answers about it."""

    def __init__(self, inner: Looks[V, R], ledger: HostedLedger):
        self.inner, self.ledger = inner, ledger

    def review(self, view: V, label: Label, prompt: str, model: ModelRecord) -> R:
        if self.ledger.ready(model, named=True):
            self.ledger.sending(model, "check", 1, [label.id])
        return self.inner.review(view, label, prompt, model)


class CountedLocator:
    """A hosted model that is shown one slice and says where one label lies on it."""

    def __init__(self, inner: LabelLocator, ledger: HostedLedger):
        self.inner, self.ledger = inner, ledger

    def locate(
        self,
        picture: Image,
        label: Label,
        prompt: str,
        model: ModelRecord,
        *,
        layout: str = "",
        traced: bool = False,
    ) -> SliceLocation:
        if self.ledger.ready(model, named=True):
            self.ledger.sending(model, "locate", 1, [label.id])
        return self.inner.locate(picture, label, prompt, model, layout=layout, traced=traced)
