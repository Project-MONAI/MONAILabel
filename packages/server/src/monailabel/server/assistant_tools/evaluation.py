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

"""Workspace evaluation-set and pending-review operations."""

import re
from typing import Literal

from pydantic import Field

from monailabel.core.errors import DomainError
from monailabel.core.evaluation import (
    EvaluationSet,
    EvaluationSetCreate,
    EvaluationSetDelete,
    EvaluationSetExtend,
    EvaluationSetPublish,
    EvaluationSetUpdate,
)
from monailabel.core.models import (
    AssistantReply,
    BatchReviewRequest,
    Contract,
    ReviewDecision,
    ReviewTarget,
)
from monailabel.core.text import counted
from monailabel.server.review_units.decisions import own_submissions
from monailabel.server.review_units.queue import saved_reviews

from .base import ToolContext, ToolRegistry


class UpdateArgs(EvaluationSetUpdate):
    set_id: str


class ExtendArgs(EvaluationSetExtend):
    set_id: str


class PublishArgs(EvaluationSetPublish):
    set_id: str


class DeleteArgs(EvaluationSetDelete):
    set_id: str


class ReviewArgs(Contract):
    verdict: Literal["accepted", "changes_requested", "pending"]
    scope: Literal["selected", "pending", "accepted", "changes_requested", "all"] = Field(
        description="Required review status filter. Use pending for pending reviews, all for all "
        "saved reviews, or selected only with explicit annotation_ids."
    )
    annotation_ids: list[str] = Field(default_factory=list, max_length=10000)
    dataset_use: Literal["all", "annotation", "evaluation"] = Field(
        default="all",
        description=(
            "Use all unless the CURRENT request explicitly restricts reviews to annotation "
            "or evaluation images. Do not carry an earlier request's dataset filter forward."
        ),
    )
    comment: str = Field(default="", max_length=4000)


def register(registry: ToolRegistry) -> None:
    ctx = registry.context

    def reply(message: str) -> AssistantReply:
        return AssistantReply(assistant="dataset", message=message, data={"page": "datasets"})

    # Evaluation cases stay out of training for good, so a set changes only on the user's words.
    def named(name: str) -> bool:
        return bool(
            re.search(
                r"(?<!\w)" + re.escape(" ".join(name.split())) + r"(?!\w)",
                " ".join(ctx.message.split()),
                re.IGNORECASE,
            )
        )

    def saved(set_id: str) -> EvaluationSet:
        record = ctx.service.store.get(EvaluationSet, set_id)
        # "The evaluation set" is enough when the project has only this one.
        only = len(ctx.service.store.list(EvaluationSet, ctx.project.id)) == 1 and re.search(
            r"\bevaluation(?:[- ]only)?[- ]set\b", ctx.message, re.IGNORECASE
        )
        if record.project_id != ctx.project.id or not (named(record.name) or only):
            raise DomainError(
                "Name the evaluation set to change, for example “Add these cases to "
                "evaluation set Holdout”. Nothing was changed."
            )
        return record

    def create(args: EvaluationSetCreate) -> AssistantReply:
        text = " ".join(ctx.message.casefold().split())
        reserve = r"\b(?:reserve|hold out|set aside|keep)\b.*\b(?:for|as)\b.*\bevaluation"
        make = r"\b(?:create|make|add|new|define|build|set up)\b.*\bevaluation(?:[- ]only)?[- ]set"
        if not (re.search(reserve, text) or named(args.name) and re.search(make, text)):
            raise DomainError(
                "Say “Create an evaluation set named” followed by its name, or “Reserve 20% "
                "for evaluation”. Its cases are then kept out of training. Nothing was created."
            )
        value = ctx.service.evaluation_sets.create(ctx.project.id, args)
        return reply(f"Created {value.name}. Its evaluation cases are kept out of training.")

    def update(args: UpdateArgs) -> AssistantReply:
        saved(args.set_id)
        value = ctx.service.evaluation_sets.update(
            ctx.project.id,
            args.set_id,
            EvaluationSetUpdate.model_validate(args.model_dump(exclude={"set_id"})),
        )
        return reply(
            f"Updated evaluation set {value.name}. Existing evaluation reservations are preserved."
        )

    def extend(args: ExtendArgs) -> AssistantReply:
        saved(args.set_id)
        value = ctx.service.evaluation_sets.extend(
            ctx.project.id,
            args.set_id,
            EvaluationSetExtend.model_validate(args.model_dump(exclude={"set_id"})),
        )
        return reply(
            f"Updated the saved case list for {value.name} without reshuffling existing members."
        )

    def publish(args: PublishArgs) -> AssistantReply:
        value = ctx.service.evaluation_sets.publish(
            ctx.project.id,
            args.set_id,
            EvaluationSetPublish.model_validate(args.model_dump(exclude={"set_id"})),
            ctx.user.id,
        )
        return reply(
            f"Evaluation version {value.number} is ready with "
            f"{counted(len(value.samples), 'reviewed case')}."
        )

    def delete(args: DeleteArgs) -> AssistantReply:
        record = ctx.service.store.get(EvaluationSet, args.set_id)
        command = " ".join(ctx.message.casefold().split()).rstrip(".!")
        name = " ".join(record.name.casefold().split())
        if record.project_id != ctx.project.id or command != f"delete evaluation set {name}":
            raise DomainError("Say “Delete evaluation set” followed by the exact set name.")
        ctx.service.evaluation_sets.delete(
            ctx.project.id, args.set_id, EvaluationSetDelete(base_version=args.base_version)
        )
        return reply("Deleted the unused evaluation set. Its cases remain reserved for evaluation.")

    registry.add(
        "create_evaluation_set",
        "Create a named reusable evaluation set from a percentage of project patient "
        "groups. Omit asset_ids for all current samples. auto_update splits future imports;"
        " other eligible cases become training cases. Only when the user asks to create "
        "one and names it, or asks to reserve cases for evaluation; never create a "
        "new set per training run.",
        EvaluationSetCreate,
        create,
        action="manage",
    )
    registry.add(
        "update_evaluation_set",
        "Rename, change percentage, freeze growth (auto_update=false), archive "
        "(archived=true) or restore a set the user named. Inspect evaluation_sets for its "
        "current base_version. Reservations persist.",
        UpdateArgs,
        update,
        action="manage",
    )
    registry.add(
        "extend_evaluation_set",
        "Add specified project samples to an existing set the user named, without "
        "reshuffling existing members.",
        ExtendArgs,
        extend,
        action="manage",
    )
    registry.add(
        "publish_evaluation_set",
        "Save/reuse a fixed evaluation version after all member reference labels are "
        "accepted. label_ids includes background and requested structures; unchanged "
        "references reuse their version.",
        PublishArgs,
        publish,
        action="manage",
    )
    registry.add(
        "delete_evaluation_set",
        "Delete an unused evaluation set only when explicitly requested. Sets with saved "
        "versions must be archived instead; evaluation cases are not released for training.",
        DeleteArgs,
        delete,
        action="manage",
    )
    # Native viewer reviews must submit inspected drafts through their own action.
    if ctx.context.viewer_actions:
        return
    registry.add(
        "review_saved_annotations",
        "Preview a decision on saved annotations. The user must confirm it in the workspace. "
        "Good=accepted, Needs changes=changes_requested, Reset to pending=pending. "
        "Use scope=pending for explicitly requested all pending reviews; otherwise selected"
        " annotation_ids. scope=all/accepted/changes_requested only when that group was "
        "explicitly requested. For imported evaluation samples, use dataset_use=evaluation. "
        "An unqualified request for all pending reviews uses dataset_use=all, even after "
        "an earlier request was limited to evaluation samples. Never submits drafts or "
        "unsubmitted predictions.",
        ReviewArgs,
        lambda args: review(ctx, args),
        action="review",
    )


def review(ctx: ToolContext, args: ReviewArgs) -> AssistantReply:
    if args.scope != "selected" and args.annotation_ids:
        raise DomainError("Choose a review scope or a specific selection.")
    project_id = ctx.project.id
    with ctx.service.store.transaction() as session:
        decisions = {d.annotation_id: d for d in session.list(ReviewDecision, project_id)}
        annotations = {
            a.annotation_id
            for a in saved_reviews(session, project_id)
            if a.annotation_id
            and (
                args.dataset_use == "all"
                or (a.split == "validation") == (args.dataset_use == "evaluation")
            )
        }
        if args.scope == "selected":
            if not args.annotation_ids or not set(args.annotation_ids) <= annotations:
                raise DomainError("Choose current saved annotations from this project.")
            identifiers = args.annotation_ids
        else:
            identifiers = [
                identifier
                for identifier in annotations
                if args.scope == "all"
                or (decisions[identifier].verdict if identifier in decisions else "pending")
                == args.scope
            ]
        # Where the project requires a different reviewer, propose only what this account
        # can decide. The decision itself is checked again when it is confirmed.
        own = set(own_submissions(session, project_id, ctx.user.id))
        left_out = sum(identifier in own for identifier in identifiers)
        identifiers = [identifier for identifier in identifiers if identifier not in own]
        items = [
            ReviewTarget(annotation_id=i, decision_id=decisions[i].id if i in decisions else None)
            for i in identifiers
        ]
    if left_out and not items:
        raise DomainError(
            "This project requires a different reviewer: you submitted every revision this "
            "request covers, so there is nothing for you to decide. Ask another reviewer, or "
            "ask a manager to turn off “Require a different reviewer” in the project settings.",
            code="different_reviewer_required",
            status=403,
        )
    if not items:
        return AssistantReply(
            assistant="review",
            message="No saved reviews match this selection.",
            data={"page": "review"},
        )
    if len(items) > 10000 or len(set(identifiers)) != len(items):
        raise DomainError("Select up to 10,000 distinct saved annotations.")
    preview = BatchReviewRequest(items=items, verdict=args.verdict, comment=args.comment)
    note = (
        "This project requires a different reviewer: "
        + (
            "1 revision you submitted is"
            if left_out == 1
            else f"{left_out} revisions you submitted are"
        )
        + " left for someone else."
        if left_out
        else ""
    )
    return AssistantReply(
        assistant="review",
        message="Check the proposed decision and revisions in Reviews. Confirm to apply changes."
        + (" " + note if note else ""),
        data={
            "page": "review",
            "review_preview": preview.model_dump(mode="json"),
            # Shown with the preview, so the count it lists is not mistaken for every match.
            **({"review_note": note} if note else {}),
        },
    )
