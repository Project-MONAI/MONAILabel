# Project agents

[Project overview](assets/overview.png) · [Case selection](assets/selection.png) · [Generate masks](assets/prepare.png) · [Choose masks](assets/generated-masks.png) · [Reviewed release](assets/release.png)

The project overview shows actions relevant to the current data and your role. A new project starts with import. Once work is underway, the first action prioritizes current drafts, assignments, requested changes and pending reviews. Select a count under **Annotation progress** to open the matching list.

Managers can preview and run project agents. Annotators can generate masks for eligible cases, including their own assignments. Annotators and reviewers can request suggestions for their own saved volume edits. The workspace assistant can open the same previews through the typed `plan_agent` tool. You can also use the controls without a chat model.

## Open a preview from chat

Try one prompt at a time in an open project. Confirm the proposed scope and model in the dialog. The same controls are available if the assistant is offline or misunderstands the request.

> Help me find CT series to import from our DICOM archive.

> Preview ranking three cases by disagreement and diversity.

> Generate masks for two cases. Let me choose the model before running.

> Preview a second read of submitted masks.

> Suggest edits on nearby slices using my saved changes.

> Check whether we are ready to train.

> Show me which reviewed cases are ready to release.

## Find data

In a new project choose **Find series**. With an existing archive use **Dataset discovery**, or open **Datasets → Import from DICOM server**. An administrator can add a DICOMweb server. Keep credentials and patient identifiers in the connection and search forms.

Set modality and other search filters, choose the maximum patient count and click **Suggest series**. The shortlist prefers the most recent study and then the series with more instances for each patient ID. It excludes unsupported series, missing patient IDs, duplicate series and previously imported series. Check the exclusion counts, any truncated search warning and the patient grouping. The suggestion uses only returned metadata. Confirm the selected series before importing.

## Select cases

Choose **Rank cases**. The default uses local appearance features. The preview reports eligible cases, patient or slide groups, targets, exclusions and the prediction count. With a trained model, the model's own validation split stays protected. You may choose an additional training setup to exclude its validation groups. Evaluation-only groups and connected copies are excluded. Assignments, pending proposals, active annotation jobs, private drafts and independent readings also affect availability.

| Method | What determines the ranking |
| --- | --- |
| Representative + diverse | Nearby cases in a normalized intensity descriptor space establish typicality. Later picks also favor distance from prior picks. |
| Cold start | Combine typicality and image detail using a reconstruction residual from two local grid scales. The balance depends on the requested count and rank correlation, inspired by [CSCS](https://arxiv.org/html/2606.20765v1). |
| Structure disagreement | Compare two automatic masks using one minus Dice for each target. Report the most divergent structure and the source K slice with the most differing voxels. Two empty masks can share a miss. |
| Disagreement + diversity | Combine structure disagreement with distance from earlier selections. |
| Effort-aware selection | Apply a bounded adjustment based on the median time of the five closest accepted corrections by image size, including any ties. With three or four observations it uses all of them. With fewer than three timed cases of that type the method falls back to disagreement and diversity. |
| Regional entropy | A trained MONAI U-Net scores local uncertainty globally and by structure. Alternate class-specific draws and global draws, with a seeded schedule inspired by [ClaSP](https://openreview.net/pdf?id=UamXueEaYW). |
| Whole-image disagreement | Rank by the fraction of pixels or voxels where two predictions differ across the full image. |
| Random | A seeded, group-aware baseline. |

Cold start and regional entropy are experimental whole-case adaptations. The former uses local intensity descriptors. The latter uses a peak pooled region to score an entire case. Their ranking scores do not establish accuracy or expected time savings. Compare selections against a random baseline on your own held-out data.

A two-model ranking runs both models on **every eligible sample**, even when requesting only one result. Check the preview before running. Remote models require confirmation and may incur charges. Model-free strategies make no inference calls. A ranking returns at most one sample per connected group.

In [My Work → Ranked cases](assets/ranked-cases.png), open the case marked **Start here**. For a batch of three, take the first three available cases in order. **Why this order?** explains the method and shows diversity values when available.

With **Representative + diverse**, rank 1 is the most typical eligible image. Each later pick balances typicality with visual variety. Diversity measures the distance to the most similar earlier pick. A higher value means the image looks less like its closest match. The comparison set changes at each step, so sorting by diversity alone loses the intended order. Rank 1 has no comparison.

Open a viewer or choose **Assign** on a case. **Assign all** and **Generate masks** apply to the available cases in the list. As cases become unavailable, the remaining cases keep their original ranks. **Up next** marks the first available case when rank 1 has left the list. The server rechecks eligibility before committing an assignment. Choose **Rank again** for a new selection.

## Inspect and correct

Choose [**Generate masks**](assets/prepare.png) in **Overview** or **My Work**. Choose an automatic model and structures. The preview estimates how many predictions the run will make. Confirm **Generate masks** to run the model and check each result for shape issues. Check flagged areas in context. Structures can be absent or disconnected.

In [**My Work → Generated masks**](assets/generated-masks.png), open a mask in a viewer to [inspect, edit and submit it](annotation.md#start-with-a-prepared-mask). To submit unchanged masks together, select up to 100 and confirm **Send to pending review**. Only the selected masks move to **Reviews**. This step reuses the predictions. A reviewer still decides whether to accept each submission.

**More options → Suggest edits on nearby slices** compares a saved edit on a zero-based source K slice to its starting proposal or submitted annotation. It suggests additions and removals near the boundary on up to four slices on each side. It skips modified neighboring slices, other labels and changes that would erase an entire slice of the structure. This is a local geometric suggestion without image registration. Review the cropped overlays, choose slices and update only your private draft. Undo is available in the confirmation dialog until it closes. Another save, submission or account change can invalidate the preview.

**Second read** compares an automatic model with an existing whole-image submission. Prioritize large disagreements, check the highlighted source slice in the viewer and record the decision in **Reviews**. This comparison cannot certify a mask, change a decision or replace an independent human reading.

## Learn from accepted references

**Learning advisor** reports training and validation groups, new or revised training cases and the latest available evaluation for a trained version. Inspect per-structure Dice changes and case regressions before changing a default. Training, comparison and promotion each use their own controls. [Training and evaluation](workflows.md#train-a-model) preserve the model-specific split and base weights.

## Check a dataset release

Choose **Check release** to preview a reviewed dataset. The report counts groups, accepted references, recorded annotation sources and coverage by structure. Coverage includes confirmed absences. Missing or unreviewed submissions, unresolved uncertainty, duplicate sources and independent evaluation groups are excluded. For region and video work, every declared unit must have a current accepted reference. The archive contains the original source and the reviewed regions or frame ranges, with no unreviewed aggregate mask.

**Prepare reviewed ZIP** rechecks the release fingerprint when capturing the dataset. If a reference or decision changed, reopen the report. Download the ZIP from the dialog or **Activity**. Read `dataset-card.md` for scope and limitations. Use `manifest.json` to match files, classes, revisions, decisions, geometry and checksums. The fingerprint identifies the release inputs. Each archived file listed in the manifest has a separate SHA-256 checksum.

As in the [Open-H Embodiment contribution workflow](https://github.com/open-h/open-h-embodiment), local checks and a dataset description help a recipient understand the material. MONAI Label uses its own image, mask and video formats. Original source files and metadata can contain identifiers. Verify approvals, consent, de-identification, licensing and intended use before sharing. Exporting creates a local archive without publishing it.

## Verify a download offline

Open **Verify download offline** in a completed export to see the command with the archive name and expected SHA-256. Run it from the download directory. The following example uses a local ZIP and checks each file against the included manifest.

```bash
monailabel-client verify-export dataset.zip
```

Use the command from the export dialog with `--sha256` to check the whole archive, including the manifest, against the server's recorded digest. The verifier reads the archive without extracting files, signing in or sending data to a service. It checks membership, file sizes and checksums, declared dimensions and affine validity, region and frame bounds, decision links, and reviewed release counts. A failure returns a nonzero exit code and a JSON report with issue codes. A valid result only covers these checks. Inspect pixels, labels and privacy separately.

This follows the separation of automated checks and human review in [Open-H 4DPhysio's validation code](https://github.com/open-h/open-h-4dphysio/tree/main/src/open_h_4d_physio) and [Open-H RF's submission guide](https://github.com/open-h/Open-H-RF/blob/main/skills/open-h-rf-submission-eval/SKILL.md).
