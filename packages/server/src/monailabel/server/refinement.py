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

"""Revision-bound, mask-aware interactive proposals on the original grid."""

import tempfile

import numpy as np

from monailabel.core.errors import Conflict, DomainError
from monailabel.core.inspection import Refinement
from monailabel.core.models import Asset, Job, Project, Proposal
from monailabel.nninteractive.refinement import InteractiveWorker
from monailabel.server.inspection import open_pair
from monailabel.server.jobs import JobContext, Jobs, Outcome
from monailabel.server.models import Models
from monailabel.server.storage import Artifacts, Store


class RefinementService:
    def __init__(self, store: Store, artifacts: Artifacts, jobs: Jobs, models: Models):
        self.store, self.artifacts, self.jobs, self.models = (
            store,
            artifacts,
            jobs,
            models,
        )
        self.worker = InteractiveWorker()

    def close(self) -> None:
        self.worker.close()

    def start(self, asset: Asset, request: Refinement, data: bytes, user_id: str) -> Job:
        project = self.store.get(Project, asset.project_id)
        model = self.models.get(project.id, request.model_id)
        if (
            asset.kind != "volume3d"
            or model.provider != "nninteractive"
            or request.label_id not in {v.id for v in project.labels}
        ):
            raise DomainError("Choose a volume, a label of the project and nnInteractive.")
        for point in request.points + request.negatives + (request.box or []):
            if len(point) != 3 or any(
                i >= n for i, n in zip(point, asset.spatial_shape, strict=True)
            ):
                raise DomainError("Choose points inside the source volume.")
        if request.box and any(a > b for a, b in zip(*request.box, strict=True)):
            raise DomainError("Order box corners from low to high.")
        shape = (2, *asset.spatial_shape)
        seed, hints = np.frombuffer(data, dtype=np.uint8).reshape(shape)
        if seed.max() > 1 or hints.max() > 4:
            raise DomainError("Use a binary target seed and valid signed hints.")
        if not (request.box or request.points or request.negatives or hints.any()):
            raise DomainError("Add a point, box, lasso or scribble.")
        if not (request.box or request.points or seed.any() or np.any(hints & 1)):
            raise DomainError("Provide a positive hint or an initial mask.")

        def check() -> None:
            with self.store.transaction() as session:
                source = session.get(Asset, asset.id)
                if source.revision != request.base_revision or open_pair(session, source):
                    raise Conflict("Source changed or independent readings are in progress.")

        check()
        # Do not retain large masks in queued jobs or publish them in job metadata.
        stream = tempfile.TemporaryFile()  # noqa: SIM115 - consumed by the queued job
        stream.write(data)
        stream.seek(0)

        def work(context: JobContext) -> Outcome:
            check()
            with stream:
                inputs = np.fromfile(stream, dtype=np.uint8).reshape(shape)
            image = self.artifacts.array(asset.image_key)
            if image.shape != (*asset.spatial_shape, 1) or not np.isfinite(image).all():
                raise DomainError("Refinement requires a finite single-channel volume.")
            mask = self.worker.predict(
                (
                    project.id,
                    asset.id,
                    str(asset.revision),
                    model.id,
                    user_id,
                    request.session_id,
                ),
                image,
                request,
                inputs,
                lambda p: context.progress(p, model.name),
            )
            context.check_cancelled()
            check()
            proposal = Proposal(
                editor_owner_id=user_id,
                project_id=project.id,
                asset_id=asset.id,
                base_revision=asset.revision,
                model_ids=[model.id],
                label_ids=[request.label_id],
                prompt="Interactive refinement",
                mask_key=self.artifacts.put_array(mask * request.label_id),
            )
            return Outcome({"proposal_id": proposal.id}, [proposal])

        return self.jobs.submit(
            "annotate",
            project.id,
            {
                "asset_id": asset.id,
                "model_id": model.id,
                "label_ids": [request.label_id],
            },
            work,
        )
