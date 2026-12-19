# Annotate with a viewer

Choose a sample in **Datasets** or use **My Work → Open next**. Open volumes in **3D Slicer** or **OHIF**, images in **QuPath** and video in **CVAT**. The [viewer guide](viewers.md) covers manual tools, model assistance, draft recovery and launch requirements.

1. Check the sample and target structures in the viewer. Inspect model suggestions and correct the mask with the viewer’s tools.
2. Submit the result from the viewer for review. If you need to record coverage for individual structures, use the coverage form below instead of submitting twice.
3. Reviewers open **Reviews** to inspect the submission, correct it in a viewer if needed, and record a decision. Region and video range reviews stay separate.

For your own scans, create a separate project from the sidebar. The synthetic demo includes two practice structures. If you import a scan into the demo and add your own targets, a full viewer submission skips unused practice structures. **Reviews** still flags empty masks for your covered targets. Restoring an older revision keeps its mask and limits coverage to the current project labels.

## Set labeling rules

Project managers can choose **Edit** below the project name. Use **Instructions for annotators** for shared directions. Open **Guidance by structure** to describe inclusion rules, exclusions or when to flag uncertainty for each existing structure. Save the changes before launching a viewer. Reopen an existing viewer to load updated guidance.

Open **Annotation guide** in Overview, My Work, Reviews or the viewer assistant. It appears only when the project has guidance. Notes follow the structure ID across color and default model changes. Keep identifying information out of instructions. Shared project instructions can be part of model requests.

## Start with a prepared mask

Choose **Generate masks** in **Overview** or **My Work**, check the model, structures and prediction count, then confirm. Open [**My Work → Generated masks**](assets/generated-masks.png).

- To inspect or edit, choose **Slicer**, **OHIF** or **QuPath** on the case. The viewer loads the generated mask when it can do so safely. Check the result, edit if needed and submit in the viewer.
- To send unchanged masks, select them, choose **Send to pending review**, check the cases and flags and confirm. This creates a pending revision for each case.

A mask with saved edits stays in the same row. Restore those edits in the viewer to submit them. **Continue editing** lists other saved work.

After editing a volume, wait for the save to finish and close the viewer. To repeat a correction, open **More options → Suggest edits on nearby slices**. Choose the slice you edited, inspect the suggestions and select the slices to update. You can undo the update before closing the confirmation dialog. Reopen the viewer and restore the updated mask before submitting. See [correction limits](agents.md#inspect-and-correct).

## Inspect one structure at a time

For a whole image or volume, choose one source for the mask.

- **My Work → More options → Record checked structures** uses the saved edits for that case. Wait for the viewer to finish saving and refresh My Work first. Slicer and OHIF share masks for the same account, source revision and mode. QuPath uses its own project.
- **Datasets → Sample actions → Submit label map** accepts a scalar NIfTI file for a volume or a single-channel PNG for a 2D image. Export integer project label IDs, with zero for background. Keep the source dimensions and, for volumes, the original affine. A rendered overlay or screenshot is unsuitable.

Choose **Present** or **Confirmed absent** for each structure you inspected. Both count toward training coverage. **Uncertain** and **Uninspected** leave the structure outside approved coverage. Confirm at least one structure. The server checks these answers against the mask. If a status conflicts with the mask, return to the viewer to check it.

**Submit for review** creates a pending revision. **Accept reviewed draft** records a Good decision for the inspected structures on a review draft. If another submission changes the revision, download the older draft and compare it with the current mask before continuing. The form keeps the draft available until you discard it.

## Ask for help and reconcile readings

In **Datasets → Sample actions**, choose **Pin a location**. Enter zero-based source I, J, K indices for a volume or row and column for an image. Use **Pin a frame** for video. Add a comment, optionally choose a structure, and select **Request help** to flag it. In **My Work → Pins and requests**, use **Locate** to see the source position and revision. The author or a reviewer can resolve a pin.

For an unsubmitted image or volume, a manager can select **Independent readings** in the sample actions and choose two distinct annotators. Ordinary submissions pause while the pair is open.

1. Each reader opens **My Work → Start reading**, works independently in their viewer and saves a private draft or exports a label map. Choose **Refresh draft** to pick up a newly saved mask. If you choose a file, it takes precedence for this reading and leaves the draft untouched.
2. Confirm every structure as present or absent and choose **Seal reading**. Each reader can seal once. These copies stay outside review and training.
3. After both readers submit, a reviewer chooses **Reconcile**, downloads both label maps and compares them on the source image in their viewer. Upload the agreed mask, confirm each structure and choose **Submit consensus**. The result goes to the ordinary review queue.

A manager can cancel an open pair. Sealed readings remain outside training and ordinary submission resumes.

## Learn from corrections

Managers can open **Overview → Correction analytics**. For submissions linked to a single-model proposal, the table shows how much foreground changed relative to the foreground union for each inspected target. Viewer-reported edit counts and time are optional. Results cover current accepted masks and exclude connected validation and evaluation groups.

Use the priorities to select cases from distinct groups for further training. Model suggestions require at least three comparable cases per model for the structure. Case mix and prompts can differ. Use held-out evaluation to measure accuracy.
