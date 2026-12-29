# Annotate and review

[Reviews](assets/reviews.png)

If you have several projects, choose **Find** above the project menu. Search by project name, label, or both. Press Enter to open a single match, or use the down arrow and Tab to reach a result. Switching projects clears selections and opens the new project's own lists.

Choose a sample in **Datasets** or use **My Work → Open next**. Open volumes in **3D Slicer** or **OHIF**, images in **QuPath** and video in **CVAT**. The [viewer guide](viewers.md) covers manual tools, model assistance, draft recovery and launch requirements.

1. Check the sample and the labels to annotate in the viewer. Inspect model suggestions and correct the mask with the viewer’s tools.
2. Submit the result from the viewer for review. If you need to record coverage for individual labels, use the coverage form below instead of submitting twice.
3. Reviewers open **Reviews** to inspect the submission, correct it in a viewer if needed, and record a decision. Region and video range reviews stay separate.

Start dataset-wide batch annotation from the main workspace. Viewer prompts annotate or edit the current image, volume or video. Exact “Undo”, “Undo that”, “Redo” and “Redo that” commands use the current viewer’s edit history without a model call.

**Reviews** flags empty masks for the labels a submission covers. Restoring an older revision keeps its mask and limits coverage to the current project labels.

## Set labeling rules

Project managers can choose **Edit** below the project name. The dialog holds the project's name and **Instructions for annotators**, the directions shared by every label. Save the changes before launching a viewer. Reopen an existing viewer to load updated instructions.

**Labels** on Overview lists the labels the project has, once it has one. Each row shows the label's color, how many of the cases with a saved mask of it are accepted and its guidance. A project manager chooses **Edit** in a row to open the label's dialog:

- **Color** is the one every viewer draws the label in. **Use the standard color again** puts back the standard anatomy color of the label's name, or the color given by its ID when the name has none.
- **Guidance for annotators** describes inclusion rules, exclusions or when to flag uncertainty for that label.

A list of more than eight labels shows the first eight and **Show all**.

On the workspace's pages and in its dialogs, a label's color stands as a small square before its name, for example on the model cards, in training results and in **Check masks**. A name that is not a label of the project yet, such as one a pretrained model offers, shows its standard anatomy color, and a new label is drawn in exactly that color. A name without a standard color shows an empty square and gets its color when it becomes a label.

The standard colors follow Slicer's GenericAnatomyColors table. A name that the table does not list takes the color of its family there, a shade apart from the family's other members: bone for vertebrae, ribs and other bones, and likewise artery, vein, muscle, cartilage, cyst and mass. Neighbors such as L1 to L5 or the twelve ribs of a side are several shades apart, and left and right differ a little in hue. Every name that VISTA3D and TotalSegmentator segment has a standard color. A menu shows the square of the chosen label beside it.

Labels are not chosen when a project is created, and neither dialog adds one. A project starts without labels and gains them where masks are made: in [Generate masks](agents.md#inspect-and-correct), which takes the names of the labels to segment, in [New label](agents.md#take-a-label-from-first-annotations-to-a-local-model), in a prompt to the assistant that names what to annotate, or with imported data that has labels. A label keeps its name and ID once it exists, so that saved masks keep their meaning.

Open **Annotation guide** in Overview, My Work, Reviews or the viewer assistant. It appears only when the project has guidance. Notes follow the label's ID across color changes. Keep identifying information out of instructions. Shared project instructions can be part of model requests.

## Organize project work

Choose a project in the sidebar. On a narrow screen, open **Menu** to switch projects or pages. The **Assistant** button opens and closes the conversation. On small screens, press Escape or tap outside the assistant to return to your page.

[My Work](assets/work.png) shows pending reviews, generated masks, ready assignments and saved edits.

In **Overview**, click the sample count under **Annotation progress** to see all samples, including evaluation-only data. **Pending review** and **Accepted** open the corresponding filtered lists in **Reviews**. On narrow screens the same rows stack vertically, with a selection box and viewer actions for each sample.

**Overview → Annotation progress** counts each source once. A source with several submitted regions or frame ranges shows **Needs changes** if any range needs changes, then **Pending review** if any still await review. Only a fully accepted set of submitted units shows **Accepted**. Coverage refers to the submitted areas. Unsubmitted areas may still need annotation.

**My Work → Pending review** and the **Reviews** sidebar count include every pending submission in the project, including unassigned cases. Each submitted region or video range counts separately. **Open review queue** and **Reviews** clear any case search and show all pending submissions.

Managers can select samples in **Datasets → Assign work**, choose **Annotate** or **Review**, then select an active project member with that role. Each case can have one assignee per task. **My Work → Manage assignments** lists assigned tasks. **Reassign** changes or clears a task. **Case reviews** searches Reviews by sample name. The annotator stays assigned after submission so a request for changes returns to the same person. The case is then back in that person's **My Work → Ready for me** with the status **Needs changes** and the reviewer's comment under it: a viewer opened to annotate shows nothing of the review.

**My Work → Open next** opens the first ready assignment. Annotators see unsubmitted cases and requests for changes. Reviewers see pending submissions, including each independently reviewed region or video range. Inspect the saved work, choose **Decide**, and optionally select **Open my next review after saving**. Each decision requires a separate confirmation.

A viewer that moves on to the next sample follows the same order without returning to the workspace: your ready assignments first, then work that is assigned to nobody, in **Datasets** order for annotation and **Reviews** order for review. Work assigned to someone else is left to them. For annotation it also leaves out a sample with open independent readings, a generated mask waiting in My Work, or another account's saved edits. For review it leaves out submissions you may not decide. Each viewer is offered only what it opens: volumes in Slicer and OHIF, images in QuPath and video in CVAT. Skipping a sample moves on to the one after it and returns to the first after the last. Submitting or deciding a sample moves on from its place in the same way, so a sample you skipped comes back after the rest. After a decision on one region or video range, the other pending ones of the same sample come next.

In **My Work**, open [**Generated masks**](agents.md#inspect-and-correct) to edit or submit model predictions. **Continue editing** lists [other saved work](viewers.md#recover-a-mask-draft). [Help requests and independent readings](#ask-for-help-and-reconcile-readings) appear separately.

Managers can expand **Team progress** to see how many currently assigned annotation cases are submitted and how many review cases are accepted. The ready count measures tasks, so one case can contribute several pending reviews. These counts describe the current queue and do not identify who performed a past action.

To choose which cases to annotate next, [rank cases](agents.md#select-cases).

## Inspect one label at a time

For a whole image or volume, choose one source for the mask.

- **My Work → More options → Record checked labels** uses the saved edits for that case. Wait for the viewer to finish [saving its draft](viewers.md#recover-a-mask-draft) and refresh My Work first. The form submits the mask of the draft alone: the time, the edits and the model proposal that the viewer kept with the draft are not sent with it.
- **Datasets → Sample actions → Submit label map** accepts a scalar NIfTI file for a volume or a single-channel PNG for a 2D image. Export integer project label IDs, with zero for background. Keep the source dimensions and, for volumes, the original affine. A rendered overlay or screenshot is unsuitable. A file on another grid is refused with both sizes, and an answer that the file contradicts is refused with the label's name: marked present with none of it in the file, or marked absent with some.

Choose **Present** or **Confirmed absent** for each label you inspected. Both count toward training coverage. **Uncertain** and **Uninspected** leave the label outside approved coverage. Confirm at least one label. The server checks these answers against the mask. If a status conflicts with the mask, return to the viewer to check it.

**Submit for review** creates a pending revision. **Accept reviewed draft** records a Good decision for the inspected labels on a review draft. If another submission changes the revision, download the older draft and compare it with the current mask before continuing. The form keeps the draft available until you discard it.

## Ask for help and reconcile readings

In **Datasets → Sample actions**, choose **Pin a location**. Enter zero-based source I, J, K indices for a volume or row and column for an image. Use **Pin a frame** for video. Add a comment, optionally choose a label, and select **Request help** to flag it. In **My Work → Pins and requests**, use **Locate** to see the source position and revision. The author or a reviewer can resolve a pin.

For an unsubmitted image or volume, a manager can select **Independent readings** in the sample actions and choose two distinct annotators. Ordinary submissions pause while the pair is open.

1. Each reader opens **My Work → Start reading**, works independently in their viewer and saves a private draft or exports a label map. Choose **Refresh draft** to pick up a newly saved mask. If you choose a file, it takes precedence for this reading and leaves the draft untouched.
2. Confirm every label as present or absent and choose **Seal reading**. Each reader can seal once. These copies stay outside review and training.
3. After both readers submit, a reviewer chooses **Reconcile**, downloads both label maps and compares them on the source image in their viewer. Upload the agreed mask, confirm each label and choose **Submit consensus**. The result goes to the ordinary review queue.

A manager can cancel an open pair. Sealed readings remain outside training and ordinary submission resumes.

## Review annotations

Inspect and correct annotations in the viewer, then submit. In **Reviews**, select rows and choose **Review decision → Good / Needs changes / Pending**. Decisions apply to submitted revisions. Selections persist across pages. A decision on more than one review, on a review that is not on the current page, or chosen with the keyboard lists its targets and asks for confirmation.

When you ask the assistant to change saved reviews, **Reviews** shows a preview. Check the decision, samples, revisions and current statuses. Edit the optional comment and confirm, or close to leave the reviews unchanged. If someone changed a decision or submitted a new revision, request a fresh preview.

A reviewer can accept a partial checklist of labels from the [coverage form](#inspect-one-label-at-a-time) for a whole source. Check the requested labels in training readiness.

A decision applies to every selected revision, including rows outside the current page. Choose **Show selected** to inspect the selection across filters, or **Clear selection** to start over. **Reset filters** shows all review states.

### Review regions and frame ranges

**Reviews → Inspect** supports separate decisions for QuPath regions, including regions of a whole slide, and CVAT frame ranges. Use [track events](video.md#review-track-boundaries) to inspect changes in visibility. The dialog's button opens QuPath on the slide or CVAT on the video, for review or for annotation as your role allows. Correct in the viewer and resubmit; unaffected scopes keep their decisions. Revise an existing pathology region instead of adding an overlapping region.

### Require a different reviewer

By default one person can annotate, submit and accept their own work. A manager can turn on **Edit → Require a different reviewer** for a project and turn it off again. While it is on, nobody can record a decision on a revision they submitted. This covers **Good**, **Needs changes** and **Pending**, decisions from the workspace, a viewer or the assistant, and managers and administrators. **Reviews** shows the reason on those rows and leaves them out of the selection. **My Work → Ready for me** leaves them out of your queue.

**Datasets → Assign work** never gives a member a review of a case in which every submitted revision is their own: the image or video itself, or each of its regions or frame ranges. It assigns the rest of the selection and reports how many cases it left out, and refuses only when nothing is left to assign. A review assignment that becomes such a case, because its reviewer then submitted the work, is no longer listed for anyone. It returns when someone else submits a newer revision or the setting is turned off, and assigning the case again replaces it.

The submitter is the account that saved the revision. A mask saved by a batch run or through the assistant belongs to the account that ran or confirmed it.

- A reviewer can correct someone else's submission in the viewer and accept the corrected revision in one step. The corrected revision then counts as the reviewer's own.
- A restored revision belongs to the account that restored it and to whoever submitted the revision it copies.
- A region or frame range keeps its submitter when a later revision leaves it unchanged. A region also belongs to whoever submitted the image revision it came from.
- A decision on a whole image or video also applies to its regions and frame ranges, so it is refused if you submitted any of them. Decide the others separately with **Reviews → Inspect**.
- A decision on several reviews is refused as a whole if one of them is yours.
- The assistant leaves your own revisions out of the decision it proposes and says how many it left out. It refuses only when every revision the request covers is yours.

Labels confirmed as reviewed during import and evaluation references accepted on import are unaffected.

### Check mask quality

Use **Reviews → Check mask** for a saved whole-image annotation or **Overview → Check masks** for all current whole-image masks. The report has two parts, each with its own count, and a mask can have flags in one part and none in the other.

**Whole image** counts pixels or voxels and face-connected components for each covered foreground label. It flags empty labels, disconnected regions and labels covering at least 90% of the image. When the previous whole-image revision covers the same label, it also flags appearance, disappearance or a size change by a factor of two or more.

**Slice by slice** lists the shape flags of the same revision: the [check that **My Work** shows on a generated mask](agents.md#inspect-and-correct), with the number found and the first five for each label. A mask that was sent to review unchanged shows the reviewer the flags its annotator saw when the mask was generated. A label that is one component in the whole image can be several regions on one slice, so **Whole image** can report one component where **Slice by slice** reports disconnected regions.

Inspect the source and annotation before deciding. An empty or disconnected label can be correct. These checks never change the annotation, block training or record a verdict. Region-only submissions and video tracks require separate inspection.
