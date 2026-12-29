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

"""Private recoverable voxel masks. A draft is never an annotation or a training sample."""

import io
import math
import zlib
from typing import Annotated, Literal

import numpy as np
from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.responses import Response
from PIL import Image
from starlette.concurrency import run_in_threadpool

from monailabel.core.errors import Conflict, DomainError, NotFound
from monailabel.core.geometry import label_counts
from monailabel.core.inspection import ReadingPair
from monailabel.core.models import Asset, Contract, Project, Proposal, Record, Role, User
from monailabel.server.access import Principal, Service, authorize, request_token
from monailabel.server.data import nifti_bytes, validate_mask
from monailabel.server.network import read_limited
from monailabel.server.service import Services
from monailabel.server.storage import Artifacts, Session

Mode = Literal["annotation", "review"]
router = APIRouter(prefix="/api", dependencies=[Depends(authorize)])


class MaskDraft(Record):
    project_id: str
    asset_id: str
    user_id: str
    mode: Mode
    base_revision: int
    proposal_id: str | None = None
    prepared: bool = False
    # What the viewer had measured on the sample when it saved this mask. A viewer that
    # restores the draft goes on from them. A draft from before they were kept has none.
    active_seconds: int = 0
    edits: int = 0


class DraftSlot(Contract):
    user_id: str
    draft: MaskDraft | None


def current(session: Session, asset: Asset, user: User, mode: Mode) -> MaskDraft | None:
    return next(
        (
            d
            for d in session.list(MaskDraft, asset.project_id)
            if d.asset_id == asset.id and d.user_id == user.id and d.mode == mode
        ),
        None,
    )


def check(service: Services, asset: Asset, user: User, mode: Mode) -> None:
    service.auth.require(user, asset.project_id, "review" if mode == "review" else "annotate")
    if asset.kind == "volume3d" and not asset.affine:
        raise DomainError("Draft masks require a volume with source geometry.")


def resolve_prepared(session: Session, artifacts: Artifacts, draft: MaskDraft) -> MaskDraft:
    # Earlier versions did not distinguish the initial copy from later viewer saves.
    if "prepared" in draft.model_fields_set or not draft.proposal_id:
        return draft
    proposal = session.get(Proposal, draft.proposal_id)
    packed = session.connection.execute(
        "SELECT mask FROM draft_content WHERE id=?", (draft.id,)
    ).fetchone()[0]
    matches = zlib.decompress(packed) == artifacts.array(proposal.mask_key).tobytes()
    return draft.model_copy(update={"prepared": matches})


def linked(session: Session, proposal_id: str, asset: Asset, user: User) -> str | None:
    """The proposal a draft may name as the model result its mask began as, or None.

    Only one that the draft's owner could submit now: pending, for this sample and
    revision, and no other person's refinement preview. Anything else is left out and
    the mask is saved all the same: a draft is never refused over its link to a model.
    """
    try:
        proposal = session.get(Proposal, proposal_id)
    except NotFound:
        return None
    if (
        proposal.asset_id != asset.id
        or proposal.status != "pending"
        or proposal.base_revision != asset.revision
        or (proposal.editor_owner_id and proposal.editor_owner_id != user.id)
    ):
        return None
    return proposal.id


@router.get("/projects/{project_id}/drafts")
def drafts(project_id: str, service: Service, user: Principal) -> list[MaskDraft]:
    roles = service.auth.roles(user, project_id)
    with service.store.transaction() as session:
        return [
            resolve_prepared(session, service.artifacts, d)
            for d in session.list(MaskDraft, project_id)
            if d.user_id == user.id
            and (
                Role.MANAGER in roles
                or (Role.REVIEWER if d.mode == "review" else Role.ANNOTATOR) in roles
            )
        ]


@router.get("/assets/{asset_id}/mask-draft")
def slot(asset_id: str, mode: Mode, service: Service, user: Principal) -> DraftSlot:
    asset = service.store.get(Asset, asset_id)
    check(service, asset, user, mode)
    with service.store.transaction() as session:
        draft = current(session, asset, user, mode)
        return DraftSlot(
            user_id=user.id,
            draft=resolve_prepared(session, service.artifacts, draft) if draft else None,
        )


@router.post("/assets/{asset_id}/mask-draft")
async def save(
    asset_id: str,
    mode: Mode,
    base_revision: int,
    request: Request,
    service: Service,
    user: Principal,
    x_draft_version: str = Header(),
    x_draft_owner: str = Header(),
    # A viewer states what it measured so far and the proposal its mask began as, which
    # may be none. A client that states neither leaves what the draft held.
    active_seconds: Annotated[int | None, Query(ge=0, le=604800)] = None,
    edits: Annotated[int | None, Query(ge=0, le=1_000_000)] = None,
    proposal_id: Annotated[str | None, Query(max_length=64)] = None,
) -> MaskDraft:
    asset = await run_in_threadpool(service.store.get, Asset, asset_id)
    await run_in_threadpool(check, service, asset, user, mode)
    if user.id != x_draft_owner:
        raise Conflict("Account changed. Reopen the viewer before saving a draft.")
    size = math.prod(asset.spatial_shape)
    body = await read_limited(request, size, "Draft exceeds the source grid.")
    if len(body) != size:
        raise DomainError("Draft dimensions must match the source grid.")

    def commit() -> MaskDraft:
        values = set(np.flatnonzero(label_counts(np.frombuffer(body, dtype=np.uint8))))
        packed = zlib.compress(body, level=1)
        owner = service.auth.authenticate(request_token(request))
        if owner.id != user.id:
            raise Conflict("Account changed. Reopen the viewer before saving a draft.")
        check(service, asset, owner, mode)
        with service.store.transaction() as session:
            source = session.get(Asset, asset_id)
            if source.revision != base_revision:
                raise Conflict(
                    "A newer revision was submitted. Your local edits have been preserved."
                )
            previous = current(session, source, owner, mode)
            if (previous.id if previous else "new") != x_draft_version or (
                previous and previous.base_revision != base_revision
            ):
                raise Conflict("A different draft was saved. Your edits remain in this viewer.")
            if not values <= {label.id for label in session.get(Project, source.project_id).labels}:
                raise DomainError("Draft contains labels outside this project.")
            if previous:
                session.connection.execute(
                    "DELETE FROM records WHERE kind='MaskDraft' AND id=?",
                    (previous.id,),
                )
            proposal, seconds, count = (
                (previous.proposal_id, previous.active_seconds, previous.edits)
                if previous
                else (None, 0, 0)
            )
            if proposal_id is not None:
                proposal = linked(session, proposal_id, source, owner)
            return put_draft(
                session,
                source,
                owner,
                mode,
                packed,
                proposal,
                active_seconds=seconds if active_seconds is None else active_seconds,
                edits=count if edits is None else edits,
            )

    return await run_in_threadpool(commit)


def put_draft(
    session: Session,
    asset: Asset,
    user: User,
    mode: Mode,
    packed: bytes,
    proposal_id: str | None,
    *,
    prepared: bool = False,
    active_seconds: int = 0,
    edits: int = 0,
) -> MaskDraft:
    item = MaskDraft(
        project_id=asset.project_id,
        asset_id=asset.id,
        mode=mode,
        base_revision=asset.revision,
        user_id=user.id,
        proposal_id=proposal_id,
        prepared=prepared,
        active_seconds=active_seconds,
        edits=edits,
    )
    session.insert(item)
    session.connection.execute("INSERT INTO draft_content(id,mask) VALUES(?,?)", (item.id, packed))
    return item


@router.post("/proposals/{proposal_id}/start-draft")
def start_draft(proposal_id: str, service: Service, user: Principal) -> MaskDraft:
    proposal = service.store.get(Proposal, proposal_id)
    asset = service.store.get(Asset, proposal.asset_id)
    check(service, asset, user, "annotation")
    if proposal.editor_owner_id or proposal.slice or proposal.volume_plane or proposal.image_region:
        raise DomainError("Choose a shared whole-image proposal.")
    with service.store.transaction() as session:
        asset = session.get(Asset, proposal.asset_id)
        proposal = session.get(Proposal, proposal.id)
        if proposal.status != "pending" or proposal.base_revision != asset.revision:
            raise Conflict("This proposal is no longer current.")
        if current(session, asset, user, "annotation"):
            raise Conflict("You already have a private draft. Resume it from My Work.")
        if any(
            p.asset_id == asset.id and not p.cancelled and not p.annotation_id
            for p in session.list(ReadingPair, asset.project_id)
        ):
            raise Conflict("Independent readings are in progress.")
        mask = validate_mask(
            service.artifacts.array(proposal.mask_key),
            asset,
            session.get(Project, asset.project_id),
        )
        return put_draft(
            session,
            asset,
            user,
            "annotation",
            zlib.compress(mask.tobytes(), level=1),
            proposal.id,
            prepared=True,
        )


def owned(session: Session, asset: Asset, user: User, mode: Mode, version: str) -> MaskDraft:
    item = current(session, asset, user, mode)
    if not item or item.id != version:
        raise Conflict("This draft has changed or was discarded. Refresh and try again.")
    return item


def draft_bytes(
    asset: Asset,
    version: str,
    mode: Mode,
    service: Services,
    user: User,
    *,
    allow_older: bool = False,
) -> bytes:
    check(service, asset, user, mode)
    with service.store.transaction() as session:
        draft = owned(session, asset, user, mode, version)
        if not allow_older and session.get(Asset, asset.id).revision != draft.base_revision:
            raise Conflict(
                "This draft is from an older revision. Download it from My Work instead."
            )
        packed = session.connection.execute(
            "SELECT mask FROM draft_content WHERE id=?", (draft.id,)
        ).fetchone()[0]
    return zlib.decompress(packed)


@router.get("/assets/{asset_id}/drafts/{version}")
def download(
    asset_id: str,
    version: str,
    mode: Mode,
    service: Service,
    user: Principal,
    nifti: bool = False,
    png: bool = False,
) -> Response:
    asset = service.store.get(Asset, asset_id)
    content = draft_bytes(asset, version, mode, service, user, allow_older=nifti or png)
    return mask_response(asset, content, nifti, png)


def mask_response(asset: Asset, content: bytes, nifti: bool, png: bool) -> Response:
    if png:
        if asset.kind != "image2d" or nifti:
            raise DomainError("PNG downloads require a 2D image.")
        buffer = io.BytesIO()
        Image.fromarray(np.frombuffer(content, dtype=np.uint8).reshape(asset.spatial_shape)).save(
            buffer, format="PNG"
        )
        return Response(buffer.getvalue(), media_type="image/png")
    if nifti:
        if not asset.affine or asset.kind != "volume3d":
            raise DomainError("NIfTI downloads require a volume.")
        content = nifti_bytes(
            np.frombuffer(content, dtype=np.uint8).reshape(asset.spatial_shape),
            asset.affine,
        )
    return Response(content, media_type="application/octet-stream")


@router.post("/assets/{asset_id}/drafts/{version}/discard-draft")
def discard(
    asset_id: str, version: str, mode: Mode, service: Service, user: Principal
) -> dict[str, bool]:
    asset = service.store.get(Asset, asset_id)
    check(service, asset, user, mode)
    with service.store.transaction() as session:
        item = owned(session, asset, user, mode, version)
        session.connection.execute(
            "DELETE FROM records WHERE kind='MaskDraft' AND id=?", (item.id,)
        )
    return {"discarded": True}
