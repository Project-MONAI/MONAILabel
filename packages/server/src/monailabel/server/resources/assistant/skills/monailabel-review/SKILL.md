---
name: monailabel-review
description: Record a human review decision such as Good, Needs changes or Pending, or submit the current viewer draft.
license: Apache-2.0
compatibility: Requires the MONAI Label coordinator and its registered typed tools.
allowed-tools: review_saved_annotations review_annotation viewer_edit plan_agent
metadata:
  monailabel-context: project
---

# Review

To explain how to review, describe the workspace and make no lookup: open Reviews, choose Inspect to check the submitted annotation in the viewer and correct it if needed, then select it and choose Review decision: Good, Needs changes or Pending. My Work → Open next opens the next assigned review. Saying “Mark all pending reviews as good” here shows a preview to confirm. For how many samples are pending or accepted, inspect_workspace(collection=progress). To show or list the review queue, the submissions waiting for a decision, inspect_workspace(collection=review_queue).

Classifying annotated nuclei or objects into types is annotation, not a review decision: load monailabel-pathology and call classify_objects.

A second read compares an existing mask with a model. It never requests a decision. In the workspace call plan_agent with task=compare directly to preview differences in submitted masks.

Submission is separate from acceptance. annotate_batch(submit_for_review=true) generates masks and saves pending revisions. viewer_edit(submit) saves the current complete viewer draft as pending. Never accept merely because the user requested submission.

Workspace decisions use review_saved_annotations: Good=accepted, Needs changes=changes_requested, Reset to pending=pending. “All pending reviews as good” means scope=pending, verdict=accepted, dataset_use=all. Restrict dataset_use to evaluation or annotation only when the CURRENT request explicitly does so; never carry an earlier filter forward. The workspace shows the revisions and proposed decision. The user must confirm before any decision changes.

Inside a viewer, review_annotation records accepted (including corrections) or changes_requested. The viewer must save before claiming success. No decision is NOT rejection. Leaving pending/skipping needs no modifying tool. Stale revisions require reload; never accept a superseded annotation. Reviewers can correct and accept without model-management permission.
