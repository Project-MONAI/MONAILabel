# Video annotation with CVAT

## Installation and launch

Install Docker with Compose 2.23.1 or newer, and FFmpeg/ffprobe. Run `./setup.sh` or prepare CVAT separately.

```bash
uv run monailabel viewer cvat
```

Open a video's **CVAT** action. First launch prepares a workspace-specific service and browser editor using your MONAI Label sign-in. Keep Docker running while annotating. Saved drafts persist in Docker volumes across server restarts.

The tab that waits for the editor lists the steps as they run, with the finished ones ticked: which part of CVAT is being downloaded and how many of its layers have arrived, starting the services, waiting for CVAT to prepare its database, then creating the task and decoding the clip. A first launch downloads CVAT's images and can take several minutes; a later one skips what is already there. The editor page then says what it is still loading until CVAT shows the first frame.

The service's database, job queue and cache each take a password generated for this installation; see [managed CVAT services](security.md#managed-cvat-services).

## Try the tool-tracking sample

Choose **Datasets → Sample datasets → Video → HyperKvasir · endoscopic tool tracking (CVAT)**. The sample includes a Snare label and a 71.28-second, 720 × 576 clip with 1,782 frames, without reference tracks. Re-importing preserves submitted annotations.

The OSF release supplies [CC BY-NC 4.0 terms](https://osf.io/mh9sj/). Cite Borgli et al., [HyperKvasir](https://doi.org/10.1038/s41597-020-00622-y). For labeled still images, see [Kvasir-Instrument](datasets.md#labeled-endoscopy-and-video).

## Annotate, track and review

To discuss a source location without changing tracks, [pin a frame](annotation.md#ask-for-help-and-reconcile-readings): choose a zero-based frame and click the site, or use **Add pin** under [Review aids](#review-aids) in an editor opened for review.

1. Import the sample, or use **Datasets → Import video** for MP4/MOV, Matroska/WebM or AVI up to 2 GiB. Labels are optional at project creation and import. Name the object when annotating. Use a patient/procedure ID shared by related clips and images.
2. Open CVAT and select a frame where the object is visible. Ask to locate it as a box or segment it as a polygon. A new object name adds a project label. The viewer saves its draft and refreshes before annotation. Alternatively, draw and select a rectangle/polygon in **Track** mode, or draw a [pixel mask](#pixel-masks) with CVAT's brush and select it.
3. Request tracking if needed. SAM 2.1 propagates the seed. First use downloads weights.
4. Inspect the result against the **Annotation guide** if one is available. Correct the draft in CVAT. **Save draft** saves to CVAT. **Submit for review** saves and publishes a pending revision in MONAI Label.
5. In **Reviews**, choose **Inspect** for each frame range. Check the source frames, then record **Good** or **Needs changes**. In a CVAT editor opened for review, **Review submitted revision** shows the latest decision and takes an optional comment. If someone else decided meanwhile, it shows their decision and asks you to decide again.

An editor opened for annotation is for annotating and submitting. Whatever your roles in the project, it shows no **Review submitted revision** and no [Review aids](#review-aids), before or after **Submit for review**. To decide on a revision or compare it, open the video from **Reviews**.

On a screen narrower than about 1525 px the CVAT editor and the MONAI Label panel do not both fit: use **Hide panel** in the page header to give CVAT the full width and **Show panel** to bring the assistant, **Save draft**, **Submit for review** and **Next sample** back. The choice is kept for the browser session, and an error shows the panel again.

**Hide annotations** in the page header stops drawing the boxes, polygons and masks on the video, so that you can see the pixels under them, and **Show annotations** draws them again. Nothing in the draft changes. An edit in CVAT, an undo or a model result that is added to the draft shows the annotations again, so that no change is made unseen.

### Go on to the next sample

**Next sample** under **Submit for review** opens the [next sample that waits for you](annotation.md#organize-project-work) in the same tab and mode, without submitting the open video. **Submit and next** submits the tracks and then opens it. The draft is saved in CVAT before the editor is left, and CVAT takes no edits while the next video is being prepared. If the draft cannot be saved, the submission is refused or the next video cannot be opened, the open video stays and the panel shows the reason. When nothing is left, the panel says **No more samples are waiting for you in this project.** and stays on the video.

In review mode, **Review item** in **Review submitted revision** chooses what a decision is about: **Whole video**, or one of the video's submitted frame ranges, listed with its status. Choosing a range shows its first frame and its latest decision. **Accept and next** and **Request changes and next** record the decision first. When another frame range of the same video waits, the editor stays open, shows that range and says so. Otherwise the next video opens on the frame range that waits there.

### Review aids

In review mode, **Review aids** at the bottom of the panel shows what a submitted revision can be compared with. An editor opened for annotation does not have it. After a reviewer's own **Submit for review** it compares the revision just submitted. Everything in it is read from saved records: opening it runs no model. What it draws over the video is not a CVAT object, so it cannot be edited, saved or submitted, and it stays visible while the annotations are hidden.

- **What changed** says for each label on how many frames it was added, changed or removed since the revision submitted before. A frame range chosen under **Review item** is compared with its own earlier revision. **Jump to changed frames** lists the changed ranges, and **Show the earlier revision on the video** draws the earlier boxes and polygons as dashed amber outlines. Between two keyframes whose polygons have different numbers of points the earlier outline is shown as on its keyframe, and the panel says so. An earlier [pixel mask](#pixel-masks) is drawn as the edge of its pixels, in the same amber.
- **Model results** lists the tracking results that were applied in the editor session of this revision and whose shapes the revision still holds, with the number of frames kept as the model proposed. **Jump to frames that differ from the model** goes to the frames that were corrected, and **Show the model result on the video** draws the stored result as dotted magenta outlines, or as the magenta edge of its pixels when the result is a pixel mask. Results of that session that left no shape in the revision are counted, not listed.
- **Labels** lists each project label with its tracks, its frames and the first frame it is seen on, or as not annotated, and jumps to that frame. Video tracks hold no answer that a label is absent or uncertain, so there is nothing to record here.
- **Pins** lists the open [pins](annotation.md#ask-for-help-and-reconcile-readings) of the video. **Go to** shows a pin's frame, where a ring marks its place while **Review aids** is open. **Resolve** is offered to the pin's author, reviewers and managers. **Add pin** pins the middle of the selected object, for a mask the pixel of the mask nearest to the middle of the rectangle around it, or the middle of the frame when nothing is selected, with your comment and, if you tick it, a request for help.

### Keyboard shortcuts

The panel's controls have the same keyboard shortcuts as in the other viewers. Each one is named in the tooltip of its control.

| Shortcut | Action |
| --- | --- |
| `Alt+Shift+U` | Update frame |
| `Alt+Shift+S` | Submit for review |
| `Alt+Shift+N` | Next sample |
| `Alt+Shift+Enter` | Submit and next; in review mode, Accept and next |
| `Alt+Shift+G` | Accept, in **Review submitted revision** |
| `Alt+Shift+R` | Request changes, in **Review submitted revision** |
| `Alt+Shift+[`, `Alt+Shift+]` | Previous and next target label |
| `Alt+Shift+M` | Hide or show the annotations |
| `Alt+Shift+P` | Move the cursor to the prompt box |

The shortcuts work while the keyboard is in the panel and while it is in CVAT, for example after a click on the video. A shortcut presses its control, so it does nothing while that control is disabled, and the decisions do nothing while **Review submitted revision** is folded or not offered, as in an editor opened for annotation. **Request changes and next** has no shortcut. If the panel is hidden, a shortcut shows it again first, except for hiding or showing the annotations. The keys are named by their place on a US keyboard.

CVAT's own shortcuts keep working: none of them holds Alt and Shift together. If you give one of these combinations to a CVAT shortcut in CVAT's settings, CVAT keeps it and the panel's control is used with the mouse. What you type in the prompt box, the review comment or the target label stays text; on macOS, where Option with a key types a character, the shortcuts are off while the cursor is in a text field. An [external CVAT service](#optional-external-cvat-service) opens CVAT's own page without the panel, so it has no MONAI Label shortcuts.

**Datasets → sample actions → Submit saved CVAT tracks** submits the last saved task from the workspace. Save any pending corrections in CVAT first. This option also works with an external CVAT service.

## Pixel masks

A track document holds boxes, polygons and pixel masks. Polygons stay the default for segmentation: a segmented or tracked object is a polygon track that you drag and reshape. A pixel mask is used in two cases.

- **The object needs one.** A polygon is the largest outer outline of the model's mask. When that outline would get more than 1% of the mask's pixels wrong on some frame, because the object has a hole or several parts, the result is added as a pixel mask on every frame of the request, and the panel says on how many frames an outline would not do. A selected polygon track is left as it was; the mask is a new object.
- **You choose the brush.** Draw a mask with CVAT's brush (**Draw new mask → Shape**), select it and ask to track it. The result is a mask on each frame, and the frame you brushed keeps your pixels.

Correct a mask with CVAT's own tools: select it, open its menu in the objects list and choose **Edit**, then use the brush, the eraser and the polygon tools and finish with the tick. CVAT has no mask tracks, so every frame holds its own mask: a correction changes one frame, and CVAT's **Propagate** copies a mask onto the following frames. CVAT draws masks faintly; raise **Opacity** or tick **Outlined borders** under **Appearance** to see them better.

A pixel mask belongs to its label, not to an object. All masks of one label on a frame are stored as one mask, which may have holes and several parts, so two instruments of one label that must stay apart need polygon tracks or two labels. Tracking from a selected mask replaces the masks of that object on the frames it tracks and leaves the others. The same holds for points and a box: **Object instance** lists the masks on the frame beside the polygon tracks, and **Update frame** or **Track range** for an object that is a mask replaces its masks with the new result, as masks. Asking to clear a label's annotations for a range of frames removes its masks there; with a mask selected, it removes the masks of that object. Within one editing session the masks of each tracked result and the masks you brushed are kept apart; in a submitted revision the masks of a label are one object.

Masks are saved, submitted, reviewed and trained on like polygons. Review ranges cover the frames whose pixels changed, the inspection dialog and [Review aids](#review-aids) draw them, and training reads their pixels, holes included. A dataset export holds them as they are stored, and its manifest says how to read the runs. A mask is never interpolated: it is stored on the frames where it changes and shown as it is until the next one.

One revision keeps masks on at most 20,000 frames, counting each label's frames, in at most four million runs of pixels; one mask has at most 100,000 runs and one tracking result at most two million. A tracked instrument on the sample clip takes about 280 runs a frame. A draft, a tracking result or a selected mask beyond a limit is refused with a sentence that names it, and the draft is kept.

## When tracking loses the target

SAM 2.1 scores on every frame whether the object is still visible. A frame is missed when that score is not positive, when the mask is under 1% of the largest the track has had, or when it is more than twice that size after the object's size had settled, which means the mask has moved onto something else.

- A target missed for fewer than 15 frames in a row and then found again was briefly hidden. Tracking continues, and the missed frames are recorded as absent (CVAT's **outside**), with no box, polygon or mask.
- A target missed for 15 frames, or still missing when the requested range ends, is lost. The track ends on the last frame where it was seen, and the remaining frames of the range get no annotation.

The assistant panel and the status line say where and why, for example "Tracking lost the target at frame 212 (7.07 s): it is hidden or has left the view." The reasons are that the target is hidden or out of view, that its mask shrank to almost nothing, or that its mask jumped onto a much larger region.

To continue the same track:

1. Go to a later frame where the target is visible.
2. Under the frame line in the assistant panel, choose the ended track and **Continue here**. The track is shown again on that frame only, with its last shape.
3. Move or reshape it onto the target and ask to track it again. To have the annotation model place it instead, ask it to find the target and continue. With an interactive model, the ended polygon track is already chosen as the object: add points or a box and use **Track range**.

Tracking starts at that frame. Earlier frames, including reviewed ones, are not tracked again or changed. Use CVAT Undo to take back **Continue here**.

A [pixel mask](#pixel-masks) has no track to continue, so it is not listed there. Go to a later frame where the target is visible, draw its mask with the brush, select it and ask to track it: the label's mask goes on from that frame, and the frames in between stay without one.

Review ranges cover the frames whose annotation changed, so the frames after a loss on a new track are not offered for acceptance. **Jump to a track event** marks the frame before a loss as "tracking lost after this frame". If an accepted range does include frames a tracker could not follow, for example after tracking again over a track that used to be longer, those frames are left out of training instead of counting as background. They stay out until the track is shown on them again. Frames where the target was briefly hidden are ordinary absent frames. **Datasets → sample actions → Track data** lists the losses in the submitted revision.

The limits are constants in `monailabel.core.video` and `monailabel.sam.video`, set from SAM 2.1 runs on clips with known visibility. A different tracker that reports absent frames gets the same 15-frame rule.

## Review track boundaries

The inspection dialog counts each track once per range, including tracks already present at the start. Use **Jump to a track event** to inspect an appearance, occlusion, return to visibility, last visible frame or tracking loss. The number after a label identifies a track in the submitted document. The list shows up to 100 events in chronological order.

Use **Previous** and **Next** to step through frames. Toggle **Show segmentation** to compare with the original pixels. Events come from recorded track states. Check the frames between them for missed objects or drift. Reopen the review after a new submission.

## Assistant prompts

```text
Locate the snare on this frame using GPT Astra.

Segment the snare and track it for 16 frames.

Track this selected tool for 16 frames.

Find the snare again and continue tracking for 60 frames.

Segment the snare throughout the whole video.

Clear the snare annotations for 16 frames.

Undo that.

Submit this annotation for review.
```

**This frame** uses no temporal tracker. **N frames** includes the starting frame. **Whole video** starts at frame 0; the target or selected manual seed must be visible there. Long jobs show progress and cancellation controls.

Choose an interactive model such as SAM 2.1, a target label and **New object** or an existing object. A model that was trained more than once is listed once, with a **Version** menu below it, and the color of the named label is shown beside **Target label**. Add positive/negative points or drag a box, then use **Update frame** or **Track range**. Inputs stay separate for each object, label and frame. Say “Clear negative points on this frame” or “Clear all inputs in the whole video” to remove them; clearing inputs preserves tracks. When the project default cannot process video, **Use chat default** leaves the toolbar inactive until you choose a compatible model. A fine-tuned SAM version segments one frame at a time: with one chosen, **Track range** is unavailable and the menu names the model to use for a range.

A selected visible, unlocked track is used as the seed. Otherwise, the configured annotation model finds the named target. A model named in your message overrides the panel selection. To use a remote model, select it in the panel or name it in your message. With **Use chat default**, a request that would send a frame to an unselected remote model stops before sending it. SAM remains the temporal tracker.

Results appear in the editable draft automatically. Unrelated tracks and frames outside the requested range are preserved. Intervening draft/revision changes reject application. Failed or cancelled tracking applies nothing. A selected track that loses its target is hidden on the rest of the requested range, including at keyframes it had there.

**Undo proposal**, or asking the assistant to undo, takes back the last applied result in one step. The draft is then as it was before the result, including a track's keyframes and where an earlier tracker had lost it. Undo is refused when the draft was edited after the result was applied, so that newer edits are kept; saving the draft is not an edit. Only the most recent result can be taken back, once. Taking a result back also empties CVAT's own undo history, so CVAT's Undo and Redo cannot return it.

Polygons use the largest outer contour of each mask. Holes and disconnected regions that hold up to 1% of a mask's pixels trigger a warning; larger ones make the result a [pixel mask](#pixel-masks). **Segmentation details → Download original masks** exports the lossless source-size PNG masks and metadata. Polygon limits are 2,048 vertices per frame and one million coordinates per proposal; shorten the range if needed.

Use rectangle/polygon tracks and masks. Other standalone shapes, rotated boxes and masks, tags, attributes, and groups or nonzero z-order on a track are unsupported. Changed/filtered frames or mismatched dimensions block submission. Convert rotated videos to upright pixels before import. Avoid editing one task from multiple tabs; submission uses its last saved state.

## Train a tool segmentation model

Accept polygon or mask ranges, create a U-Net for the tool, then train from approved samples under the [learning rules](workflows.md#train-a-model). Frames from one procedure stay together, so one video can train without evaluation and percentage evaluation needs a second procedure.

Name the trained model in CVAT to segment later frames. SAM still handles requested temporal propagation; this workflow does not train a tracker.

## Troubleshooting

**The editor reports too little free space.** MONAI Label keeps 1 GiB free on the disk that holds the workspace and, for the managed service, on the disk that holds Docker's data, where CVAT keeps its database and decoded frames. Opening a video for the first time also needs room for CVAT's copy of the clip. Opening, saving and submitting are refused below that, and the message gives the free space and says which of the two disks is short; the server log names the directory. Free space there and repeat the step; saved drafts are kept. Only free space counts. CVAT's own rule, which stops it once a disk is 90% full however much room is left, is turned off.

**The editor reports that CVAT stopped accepting work.** The page names what the managed service reports in place of the editor: its database, cache or permission service is not answering, or the server is short of memory. A request to track gives the same reason instead of starting. Check that Docker is running. A service that has just started can need a minute.

**The editor reports that CVAT's service passwords cannot be read safely, are incomplete or are in a file other accounts can use.** The managed service is not started with passwords it cannot trust. The file is `credentials.env` under `.cache/cvat/` in the workspace; the server log gives its path. Delete that file and open the editor again. New passwords are generated and applied in place; saved drafts are kept.

## API and data retention

See `/docs` on the running server for video, frame, track, proposal and review schemas. Frames are zero-based. Original timestamps are `start_time + timestamps[i]`. Boxes use `[left, top, right, bottom]`; polygons use flat source pixel-edge coordinates `[x1, y1, ...]`. A pixel mask is `left`, `top`, `width`, `height` and `rle` in source pixels: the lengths of runs of pixels, row by row over that rectangle, alternately outside and inside the mask and starting outside, so the first run may be 0. A track holds one kind of shape. A mask keyframe is held until the next keyframe of its track, and a document that holds masks is stored in one form: each mask cropped to its pixels, a keyframe only where the mask changes, a copy of the last mask marked `outside` on the first frame without one, and one mask track for each label after the other tracks, in label order. Other forms are refused. To track from a mask through the API, send it as the `seed` of `/api/videos/{id}/track` with `output` set to `mask`. `/api/videos/{id}/interactive` takes `output` set to `mask` when the object named by `client_id` is a mask.

A tracking job that lost its target reports `tracking_loss` in its result, and its proposal has `loss`: the first frame without the target, its time in seconds, the reason (`absent`, `collapsed` or `expanded`) and `stop`, the end of the requested range. The proposal's last keyframe is the absent one that ends the track. A submitted track keeps the same record in `losses` while it still ends at that frame. To continue an ended track through the API, send its CVAT client ID as `client_id` with a seed on the later frame to `/api/videos/{id}/track`, or as `client_id` to `/api/videos/{id}/find-and-track`.

**Evaluation only** excludes the procedure from all training. After import, Datasets shows the new clip under the matching filter. When you reopen Datasets, select **Evaluation only** to see reserved clips. Tracking metrics are not implemented. Supply grouping explicitly; differently encoded duplicates cannot be inferred reliably.

Deleting samples checks active jobs and learning history. CVAT tasks and volumes, including drafts, remain and require separate retention management.

## Optional external CVAT service

External mode uses CVAT's own UI and accounts. The embedded assistant is available in managed mode.

```bash
sudo apt-get install ffmpeg
export MONAILABEL_CVAT_COMPOSE=packages/viewers/src/monailabel/viewers/resources/cvat/compose.yaml
[ -f cvat.env ] || (umask 077 && uv run python - > cvat.env <<'PY'
import secrets

for service in ('POSTGRES', 'REDIS', 'KVROCKS'):
    print(f'MONAILABEL_CVAT_{service}_PASSWORD={secrets.token_urlsafe(32)}')
PY
)
docker compose --env-file cvat.env -f "$MONAILABEL_CVAT_COMPOSE" up -d
docker compose --env-file cvat.env -f "$MONAILABEL_CVAT_COMPOSE" exec server python manage.py createsuperuser
```

The Compose file holds no password and does not start without `cvat.env`, which gives CVAT's database, job queue and cache one each. Keep the file private and pass it to every Compose command for this service. A database volume created by an earlier version of the Compose file is given its password when the service next starts, and keeps its data.

Wait for initialization before creating the user. The UI is at `http://localhost:8093`; backend port 8092. Override them with `MONAILABEL_CVAT_UI_PORT` and `MONAILABEL_CVAT_API_PORT` when starting Compose.

Request a token without putting the password in shell history:

```bash
export MONAILABEL_CVAT_URL=http://localhost:8093
read -r -p 'CVAT username: ' MONAILABEL_CVAT_USERNAME
export MONAILABEL_CVAT_USERNAME
MONAILABEL_CVAT_TOKEN="$(uv run python - <<'PY'
import getpass
import os
import httpx

username = os.environ['MONAILABEL_CVAT_USERNAME']
password = getpass.getpass('CVAT password: ')
response = httpx.post(
    os.environ['MONAILABEL_CVAT_URL'] + '/api/auth/login',
    json={'username': username, 'password': password},
    timeout=30,
)
response.raise_for_status()
print(response.json()['key'])
PY
)"
export MONAILABEL_CVAT_TOKEN
uv run monailabel
```

Keep the token in the server environment or secret manager. Set `MONAILABEL_CVAT_PUBLIC_URL` when the browser uses a different origin; neither URL accepts embedded credentials. Restart after configuration. MONAI Label manages CVAT when neither `MONAILABEL_CVAT_URL` nor `MONAILABEL_CVAT_TOKEN` is set; the public URL is ignored without `MONAILABEL_CVAT_URL`.

The browser account needs access to tasks created by the token's account. Administer external CVAT permissions separately; MONAI Label roles do not provision CVAT accounts or SSO.
