# Datasets, models and learning

[Datasets](assets/datasets.png) · [Models](assets/models.png) · [Reviews](assets/reviews.png)

Choose a project in the sidebar. On a narrow screen, open **Menu** to switch projects or pages. The **Assistant** button opens and closes the conversation. On small screens, press Escape or tap outside the assistant to return to your page.

**Explore synthetic demo** creates a separate project with generated images and the [standard model presets](providers.md). The optional CLI demo trains a local model on one reviewed synthetic case, compares it with a model trained on the full training split and tests promotion on held-out cases. Each project keeps its own model choices.

## Import data

In **Datasets → Import files**, choose **Annotation & training** or **Evaluation only**. Evaluation-only groups stay out of every model's training.

Image/label pairs match by filename. Label suffixes may be `_mask`, `_label`, `_labels`, `_seg` or `_segmentation`. Map foreground values under **Structures in these labels**. Zero is background. Evaluation imports accept the supplied references immediately and exclude them from training. For annotation/training imports, mark labels reviewed only after inspecting them.

Use **Advanced options** for patient/slide grouping and provenance. Related cases and exact decoded-image duplicates stay together. Re-imports preserve existing annotations. Partial failures identify cases to retry.

Deleting samples also deletes their assignments, private mask drafts, pins, readings, annotations, proposals, reviews and related activity. Structures introduced or used by those samples are removed when no remaining sample, saved model, annotation or viewer needs them. Their per-structure defaults are removed too. Deleting every sample clears leftover unused structures, so a later import does not inherit unrelated targets from the old dataset. Empty unpublished evaluation imports are removed. Saved learning and evaluation references still protect their source samples from deletion.

Supported images are scalar NIfTI and bounded PNG/JPEG/TIFF/SVS. Labels must be integer NIfTI/PNG/TIFF maps with matching geometry. Import limits are 128 MiB per file, 256 MiB decompressed NIfTI, 67,108,864 voxels, 16,777,216 image pixels and 31 foreground structures. See [DICOM import](viewers.md#dicom-import-and-viewing) and [video import](video.md).

## Sample datasets

Use **Datasets → Sample datasets** for [downloadable templates](datasets.md). Choose images only, images with labels or unlabeled test images where available. Evaluation imports require labels.

```text
Import 10 spleen images from Medical Decathlon to start annotation

Import 80% of Decathlon spleen images for annotation and 20% with labels for evaluation
```

A combined percentage import uses the whole labeled section unless a count is given and rounds evaluation up to whole source groups. It is separate from each model's training split. Published evaluation references are accepted on import; labels in the annotation/training portion still need review.

## Organize project work

Use **Edit → Guidance by structure** to [share labeling rules](annotation.md#set-labeling-rules). [My Work](assets/work.png) shows pending reviews, generated masks, ready assignments and saved edits.

In **Overview**, click the sample count under **Annotation progress** to see all samples, including evaluation-only data. **Pending review** and **Accepted** open the corresponding filtered lists in **Reviews**. On narrow screens the same rows stack vertically, with a selection box and viewer actions for each sample.

**Overview → Annotation progress** counts each source once. A source with several submitted regions or frame ranges shows **Needs changes** if any range needs changes, then **Pending review** if any still await review. Only a fully accepted set of submitted units shows **Accepted**. Coverage refers to the submitted areas. Unsubmitted areas may still need annotation.

**My Work → Pending review** and the **Reviews** sidebar count include every pending submission in the project, including unassigned cases. Each submitted region or video range counts separately. **Open review queue** and **Reviews** clear any case search and show all pending submissions.

Managers can select samples in **Datasets → Assign work**, choose **Annotate** or **Review**, then select an active project member with that role. Each case can have one assignee per task. **My Work → Manage assignments** lists assigned tasks. **Reassign** changes or clears a task. **Case reviews** searches Reviews by sample name. The annotator stays assigned after submission so a request for changes returns to the same person.

**My Work → Open next** opens the first ready assignment. Annotators see unsubmitted cases and requests for changes. Reviewers see pending submissions, including each independently reviewed region or video range. Inspect the saved work, choose **Decide**, and optionally select **Open my next review after saving**. Each decision requires a separate confirmation.

In **My Work**, open [**Generated masks**](assets/generated-masks.png) to edit or submit model predictions. **Continue editing** lists [other saved work](viewers.md#recover-a-mask-draft). To confirm individual structures, choose **More options → Record checked structures** on the saved edits. [Help requests and independent readings](annotation.md#ask-for-help-and-reconcile-readings) appear separately in **My Work**.

Managers can expand **Team progress** to see how many currently assigned annotation cases are submitted and how many review cases are accepted. The ready count measures tasks, so one case can contribute several pending reviews. These counts describe the current queue and do not identify who performed a past action.

### Choose cases for active learning

Choose **Overview → Case selection** or **My Work → Rank cases**. Start with representative sampling for a local ranking without inference. With two compatible models, compare disagreement for a particular structure and favor different appearances. The [project agents guide](agents.md) explains all methods, model calls and exclusions.

In [My Work → Ranked cases](assets/ranked-cases.png), open the case marked **Start here** and work down the list. The list includes at most one image per patient or slide group. Once a case leaves the ranking, **Up next** marks the first available pick. Expand **Why this order?** for the selection method and any diversity values. You can assign a single case, assign the entire list or choose **Generate masks**. Ranking leaves annotations and review decisions unchanged.

For accepted cases, [Correction analytics](annotation.md#learn-from-corrections) ranks cases with the largest changes to a model preview. Managers can preselect them for training while keeping evaluation and validation groups separate.

## Review annotations

Start dataset-wide batch annotation from the main workspace. Viewer prompts annotate or edit the current image, volume or video. Exact “Undo”, “Undo that”, “Redo” and “Redo that” commands use the current viewer’s edit history without a model call.

Inspect and correct annotations in the viewer, then submit. In **Reviews**, select rows and choose **Review decision → Good / Needs changes / Pending**. Decisions apply to submitted revisions. Selections persist across pages.

When you ask the assistant to change saved reviews, **Reviews** shows a preview. Check the decision, samples, revisions and current statuses. Edit the optional comment and confirm, or close to leave the reviews unchanged. If someone changed a decision or submitted a new revision, request a fresh preview.

On the [coverage form](annotation.md#inspect-one-structure-at-a-time), confirmed presence and confirmed absence count as inspected. An uncertain or uninspected structure stays outside that model target's approved coverage. A reviewer can accept a partial structure checklist for a whole source. Check the requested labels in training readiness.

### Check mask quality

Use **Reviews → Check mask** for a saved whole-image annotation or **Overview → Check masks** for all current whole-image masks. The report counts pixels or voxels and face-connected components for each covered foreground label. It flags empty structures, disconnected regions and structures covering at least 90% of the image. When the previous whole-image revision covers the same label, it also flags appearance, disappearance or a size change by a factor of two or more.

Inspect the source and annotation before deciding. An empty or disconnected structure can be correct. These checks never change the annotation, block training or record a verdict. Region-only submissions and video tracks require separate inspection.

For accepted CT or MR volumes imported from DICOM, the sample actions menu in Datasets offers [DICOM SEG export](viewers.md#export-a-reviewed-dicom-segmentation).

### Export a reviewed dataset

Choose **Check release** on the project overview. Check eligible samples, exclusions, source groups, reviewed coverage per structure and annotation sources. **Prepare reviewed ZIP** creates [a release with a dataset card](agents.md#check-a-dataset-release). Use **Datasets → Export** for explicit selections and revision history.

## Create and manage models

**Models → Add model** connects a hosted/deployed endpoint or creates a trainable model. Use its name in chat. **Make default** changes future annotation; training does not change the default.

- VISTA3D: CT annotation and fine-tuning.
- TotalSegmentator CT / MRI: separate 3 mm models, annotation, fine-tuning and continuation.
- U-Net: 2D/3D scratch training, fine-tuning and continuation.
- nnU-Net v2: automatically planned CT / single-sequence MRI training for custom targets; see [setup](providers.md#nnu-net-v2).
- SAM 2.1 / MedSAM2: local inference with spatial prompts.
- Hosted vision: image/slice annotation, localization and classification through supported adapters.

Use **Training → Rename / Delete** for trainable models and **Annotation** for annotation-only connections. Base models cannot be deleted. Active jobs and dependent uses must be resolved first. Completed run records are retained.

Store keys in **Models → API keys** or server environment variables. Back up `secrets.key` with the database. See [model connections](providers.md).

## Review regions and frame ranges

**Reviews → Inspect** supports separate decisions for QuPath regions and CVAT frame ranges. Use [track events](video.md#review-track-boundaries) to inspect changes in visibility. Correct in the viewer and resubmit; unaffected scopes keep their decisions. Revise an existing pathology region instead of adding an overlapping region.

Accepted regions and polygon frame ranges can train a 2D U-Net. Unreviewed pixels are excluded from loss. Boxes alone cannot train segmentation. Polygons with changing vertex counts need explicit keyframes; conflicting class overlaps must be corrected.

## Train a model

In **Models → Training → Start training**, choose structures and an evaluation option:

| Option | Behavior |
| --- | --- |
| Without evaluation | Train accepted samples, including a single source; report no held-out score |
| Fixed | Use a named accepted reference set excluded from all training |
| Percentage-based | Maintain a stable, model-specific split over independent source groups |

Patient, slide and procedure groups stay together. Percentage splits need at least two groups. Existing assignments remain fixed; previously trained cases cannot move into evaluation. Each run freezes image and annotation revisions.

**Filter samples** narrows training only; evaluation references stay fixed. Grouping can make a sample limit return fewer cases. **Training settings** overrides epochs, steps, batch/crop size, learning rate, device and other recipe settings for the run. Patch-sampled epochs need not visit every image.

Choose **Check readiness** in the training form to preview the current run. Expand the case list to see training and held-out groups, sample counts and exclusions such as pending review, missing structure coverage or reserved evaluation data. Edit the settings and check again to update the preview. The preview is read-only. It leaves splits, published references, snapshots and jobs unchanged. Starting training checks the current workspace again.

## Compare and manage evaluation sets

In **Models → Evaluation**, choose the model to evaluate and a model to compare against. The page checks the references and both training histories before enabling **Compare models**. It shows the sample count, structures and source. Both models are scored on the same accepted labels.

Choose an active fixed set when one is available. With no active set, the comparison uses the validation samples saved with the model to evaluate, then falls back to accepted project validation cases if the run has none.

If training used every case, choose **Import evaluation data** and supply images and labels from independent patients or slides. The page keeps both models selected and checks the imported set. Reviewing the training cases again cannot make them independent. For a new model, choose **Create percentage-based set** before the first training run to reserve cases for later comparisons.

**Save evaluation references** publishes corrected or expanded labels. Pending reviews or incomplete coverage block publication.

**Manage evaluation sets** supports rename, archive, restore and case inspection. Select existing cases in Datasets before adding them. Archiving or deleting a set does not release evaluation reservations; sets with saved references cannot be deleted.

Known training lineage and duplicate images are excluded. Project reservations cannot establish whether a base model saw public data during upstream pretraining.

## Results and logs

[Training results](assets/training.png) · [Case comparison](assets/comparison.png)

Models trained from the same setup have version labels such as **v1** and **v2**. Check the version before choosing a model or comparing results.

**Activity → View logs** shows job progress; **Download full log** exports events. **Results** shows losses, model/checkpoint information and available evaluation scores; **Download report** exports JSON.

Dice/IoU pool voxel counts per foreground structure. Mean Dice averages those structure scores. Runs without evaluation have no held-out score. A failed evaluation keeps the completed checkpoint; **Retry evaluation** retries scoring. Cancelled training publishes no incomplete checkpoint.

Open **Overview → Recent model comparisons → Results** or the comparison job in **Activity**. New comparisons list held-out cases by increasing candidate Dice. A case score pools all evaluated foreground labels and samples for that source. Correctly labeled foreground contributes to the intersection. Unreviewed pixels are ignored. A dash means the reference and prediction both lack foreground.

The left preview shows the candidate and the right shows the baseline on the same reference. For sources with several samples the preview uses the sample with the most candidate errors. For a volume it shows the source K slice with the most errors. The reduced previews show mask differences only. Use the legend to distinguish matches, missed or extra foreground, incorrect labels and ignored pixels. Viewer links open the current source revision, which can be newer than the scored reference.

## Try the Spleen learning workflow

Send each prompt separately and wait for completion. Inspect the labels before confirming the proposed review decision.

<!-- spleen-prompts:start -->

> Create new project "Radiology - Spleen Segmentation"

> From Medical Decathlon Spleen Dataset import 80% images only for annotation and remaining 20% images+labels for evaluation.

> Run VISTA3D segmentation to annotate spleen for first 5 images and submit for review.

> Mark all pending reviews as good

> Create VISTA 3D based model "VISTA3D-Spleen" for spleen

> Finetune VISTA3D-Spleen and use fixed Decathlon Spleen set for evaluation

> Compare VISTA3D-Spleen vs VISTA3D against fixed Decathlon Spleen set

<!-- spleen-prompts:end -->
