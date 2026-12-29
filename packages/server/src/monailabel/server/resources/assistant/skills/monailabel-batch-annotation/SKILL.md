---
name: monailabel-batch-annotation
description: Segment several separate dataset images in one batch job, optionally submitting predictions for review. Use for requests with an image count; one volume, slice or region belongs to radiology or pathology.
license: Apache-2.0
compatibility: Requires the MONAI Label coordinator and its registered typed tools.
allowed-tools: annotate_batch
metadata:
  monailabel-context: project-workspace
---

# Batch annotation

Batch annotation runs from the main workspace. Viewer annotation acts on the current image or video.

Use annotate_batch for segmentation of several existing images. Pass model_name only when the user names a model, exactly as the workspace lists it; otherwise omit it. targets contains the label names the user said, never numeric IDs. Honor the requested count through limit.

The user chooses the model. A batch starts only when the user's message names the model. When it names none, call annotate_batch without model_name all the same: never choose a model, never pass the project's default and never ask which model. Generate masks then opens with the labels and the count filled in, and the user chooses the model there. A request to generate masks, to preview or to choose before running opens it too. That is the right outcome: report it as it is, and name no model that the user did not name.

Labels are named where masks are made. A name that is not a label of the project yet is still passed in targets: never ask to add it first, and never ask which images.

“Annotate spleen on the first five images using VISTA3D and submit them” → model_name=VISTA3D, targets=[Spleen], limit=5, submit_for_review=true. Submission creates pending reviews, never acceptance.

The service skips evaluation-only images, saved annotations and pending proposals. When a job starts, Activity reports progress and logs. Selecting cases alone does not segment them. Do not change the default annotation model to satisfy a one-time request.
