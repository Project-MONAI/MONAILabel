# Viewers

Open a sample from **Datasets** to annotate or **Reviews** to inspect a submission. Viewer buttons open annotation mode for managers and annotators. A reviewer without annotator access gets review mode, and only for samples with a submitted annotation. The assistant shows an [annotation guide](annotation.md#set-labeling-rules) when the project has instructions or label notes.

| Data | Viewer | Screenshot |
| --- | --- | --- |
| Scalar volumes | 3D Slicer on the workstation or in a browser desktop | [3D Slicer](assets/slicer.png) |
| Pathology images and whole slides | QuPath | [QuPath](assets/qupath.png) |
| DICOM or scalar NIfTI | OHIF | [OHIF](assets/ohif.png) |
| Video | CVAT | [CVAT](assets/cvat.png) |

## Viewer versions

The managed installers pin [3D Slicer 5.12.4](https://download.slicer.org/), [OHIF 3.14.0](https://github.com/OHIF/Viewers/releases/tag/v3.14.0), [QuPath 0.7.1](https://github.com/qupath/qupath/releases/tag/v0.7.1) and [CVAT 2.86.0](https://github.com/cvat-ai/cvat/releases/tag/v2.86.0). An explicit desktop path, prepared OHIF build or external CVAT deployment can supply a different version. Use the matching MONAI Label extension when rebuilding OHIF. For research, [third-party notices](../THIRD_PARTY_NOTICES.md#citations) gives the citation each viewer asks for.

## Local and remote launch

On localhost, Slicer and QuPath open native windows. The Linux server needs access to your graphical session. Start it from a desktop terminal with the correct `DISPLAY` and X authorization. If `DISPLAY` is missing, the server selects a [browser desktop](#browser-desktop-server-setup), as it does for network connections. Use `/datasets?desktop=browser` to choose a browser desktop explicitly, including over SSH forwarding. OHIF and CVAT always open in the browser.

A native Slicer runs with your own Slicer settings, which MONAI Label does not change. By default they let Slicer ask `download.slicer.org` when it starts, at most once a day, whether a newer release exists; **Automatically check for updates** under **Edit → Application Settings → General** in Slicer turns that off. Slicer can also fetch its extension catalogue from `slicer-packages.kitware.com` once, when it starts with a new settings file in an installation that was started before; that check has its own setting on the **Extensions** page of the same dialog.

Browser desktops resize with the tab. In a MONAI Label session, QuPath keeps an image that fills its viewer fitted when the viewer changes size, as it does when a desktop takes the size of its tab; once you zoom or move the image, it stays as you left it. If the desktop client fails to load, choose **Reload display** to retry in the same viewer session. The side toolbar provides a keyboard, touch controls and **Clipboard → Paste into viewer / Copy to computer**.

Submit or save drafts before closing. Closing the last tab ends the desktop after ten seconds; **End session** closes it immediately. Refresh and network interruptions preserve the session. Reconnecting renews the viewer's sign-in, which otherwise expires after 12 hours, and at the latest 24 hours after the sign-in of the browser that last connected. A desktop left without a connection for about a day and a half keeps running, but its viewer stays signed out: end it under **Browser desktops** and open the sample again. Server restarts retain running containers, but crashes/reboots lose unsaved native state. Saved desktop files remain under `workspace/viewers/desktop/`.

### Browser desktop server setup

Requires Linux x86_64/ARM64 and a local Docker daemon. See [Spark](spark.md) for ARM64 viewers and [Docker deployment](docker.md) for running the backend in a container.

Configure [HTTPS and allowed hosts](security.md#remote-access) for remote access. Reverse proxies must forward WebSocket upgrades for `/desktop/`; one on another machine or container must also be a [trusted proxy](security.md#reverse-proxies-and-https).

A desktop has no network. Its viewer reaches this server's API through a private socket and nothing else: no other service on the server's computer, no local network and no internet. The viewer connects to the server's own listener, not through a reverse proxy, so the server must accept IPv4 connections. Over plain HTTP or with the `--https` certificate the viewer uses `127.0.0.1`, `localhost` or else the alphabetically first host name among the allowed hosts. If that list holds only other IP addresses, add `localhost` to it. With your own certificate the viewer uses the host name you opened the workspace with, which the certificate must cover. If you open the workspace by IP address, set `MONAILABEL_DESKTOP_BACKEND_URL` to an address with such a name, for example `https://label.example.org`. The certificate must come from an authority the desktop image trusts. For private development certificates, terminating TLS at the proxy avoids installing the CA in each viewer container.

| Setting | Default |
| --- | --- |
| `MONAILABEL_DESKTOP_LIMIT` | 8 desktops; 0 turns browser desktops off |
| `MONAILABEL_DESKTOP_USER_LIMIT` | 4 desktops per account |
| `MONAILABEL_DESKTOP_MEMORY` | 8g per desktop |
| `MONAILABEL_DESKTOP_CPUS` | 4 per desktop |
| `MONAILABEL_DESKTOP_NETWORK` | `none`; `host` is described below |

Desktops use software rendering. Each runs in its own container under the server's account, with a read-only system and its own session files. Its viewer signs in as the user who opened it and has that user's access. The server never treats its requests as coming from the server's own computer, so a desktop cannot create the first administrator, read local viewer files or pass as a local proxy. Anyone who can open a sample can start a desktop and run viewer scripts in it. Viewer features that need a network do not work there: Slicer's Extensions Manager, sample data downloads, DICOM networking and `pip install`, and QuPath's update check and extension catalogs. Slicer keeps its settings for that desktop only: nothing it saves reaches the shared installation or another session. It starts there with its automatic checks for a newer release and for updated extensions turned off.

`MONAILABEL_DESKTOP_NETWORK=host` restores those features by giving every desktop the server's network. A viewer script can then reach every service that the server host can reach, including services bound to localhost such as model endpoints, CVAT, Orthanc and the host display, and the server no longer tells its requests from local ones. Use it only when you would trust every project member with that. The server does not start desktops with any other value.

With `MONAILABEL_DESKTOP_LIMIT=0`, running desktops stop being reachable and can be ended from **Browser desktops**. Project access and session ownership are checked during display connections.

Administrators see every running desktop under **Browser desktops** and can end it. Project managers see and can end those of their projects. Ending a desktop discards unsaved work in its viewer. [Disabling an account or removing a project member](security.md#create-and-manage-accounts) ends its desktops too.

The desktop socket directory, `monailabel-desktop-…` under `MONAILABEL_DESKTOP_SOCKET_DIR` or the system temporary directory, must belong to the server account with mode `0700`, and its parent must not be writable by other accounts unless it is a sticky directory such as `/tmp`. If another account created it, desktops do not start. Remove it or choose another directory. The server connects only to the display socket a desktop created itself, never to a link placed there. Each desktop's API socket is in a directory of its own there, which the desktop can read and not change; the server removes it when the desktop ends. After a server restart, desktops that kept running are connected again.

## Annotate and review

Choose a compatible model and name the target and scope. A model that reads one slice at a time, such as a vision-language model, annotates the slice in view of a volume. It annotates every slice, with one request per slice, only when the request asks for that in words, such as `Segment spleen in the whole volume.`, `on all slices` or `in 3D`; the reply to a slice request says how many slices that would be. Inspect and correct results before submitting; [Annotate and review](annotation.md) covers submission, label coverage and decisions. Review mode shows the latest decision. If a colleague decides while you inspect, the viewer shows their decision and asks you to decide again instead of overruling it.

With each mask they save, Slicer, OHIF and QuPath send how long you worked on that sample and how many edits you made. A second counts when there was input from you in the viewer, such as a mouse press, a drag, the wheel or a key, within the 30 seconds before it; moving the pointer alone does not count, and neither does time away or waiting for a model. An edit is one change of the mask, however many pixels it covers. Both start at zero when a sample opens, go on from a draft that you restore or, in QuPath, reopen, and start again after a saved submission. A Slicer or OHIF draft keeps both as of its last save, whichever of the two viewers, session or browser restores it, and a draft that is discarded or replaced takes them with it. Nothing else about what you did is sent: no times of day and no list of actions. The server keeps the two numbers with the [correction record](implementation.md#data-and-learning) of a mask that started from a model's proposal, was submitted or accepted with coverage answers or was corrected by a reviewer, and of any other submitted mask that comes with time or edits, such as one drawn from nothing. That last record names no model: it counts as time at work and never as a correction of a model's mask. An annotator's draft also keeps which model proposal its mask began as, so a mask submitted after a restore, or from a reopened QuPath draft, still counts as a correction of that proposal. When the proposal no longer stands, because it was decided meanwhile or was made for an earlier revision, the mask is submitted without it. Each viewer's section says what it counts as an edit.

## Recover a mask draft

Slicer and OHIF save edits to a private workspace draft after about 1.5 seconds of inactivity. Wait for **Your edits are saved** in Slicer or **Private draft saved** in OHIF before closing a viewer. A crash before that point can lose recent edits. If a save fails, the viewer shows **Draft not synced** with the reason. A connection or server failure is retried until it succeeds; a refused save, such as a mask that is too large or revoked access, is reported and not retried. OHIF also asks before you leave a page whose edits are not saved, and **Return to workspace** waits up to ten seconds for the last save first. These viewers share a source-grid mask for the same account, volume and mode. Annotation and review each have their own draft. QuPath keeps its own local project.

In **My Work**, a [generated mask](agents.md#inspect-and-correct) with saved edits stays in its row and **Continue editing** lists other saved work. In Slicer or OHIF, reopen in the same mode and choose **Restore draft** to recover changes from the same submitted revision. Undo intervening local changes before restoring. While an earlier draft is waiting, the viewer does not save over it: restore it, or choose **Replace with current mask** to delete it and save the mask in the viewer. If replacing fails, the viewer says so and keeps the earlier draft; choose **Replace with current mask** again. If a newer revision has been submitted, download the older draft as NIfTI for volumes or a label PNG for 2D images. Discard a draft only when you no longer need it.

The saved mask keeps pixel or voxel IDs on the source grid. With it the draft keeps the [time and the edits](#annotate-and-review) measured so far and, for an annotator, the model proposal the mask began as. Undo history, inference settings, prompts, point and box hints, scene objects and review comments stay local. Saving a draft leaves submissions, decisions and training inputs unchanged. Submitting from the viewer clears the draft it used. Submitting from the [coverage form](annotation.md#inspect-one-label-at-a-time) leaves the saved draft available for download. An earlier draft that you never restored stays available in My Work.

## Slicer

New Slicer windows launched from MONAI Label start maximized. Restoring the window lets you resize it normally.

Use **Manual editing** for Slicer’s Segment Editor and **Ctrl+Enter** for chat. Select the intended source-aligned Red, Yellow or Green view for slice requests. When a model's result is applied and none of the slice views shows any of it, the views go to the slice on which the result is largest and keep their zoom; when a view already shows part of it, or the result adds nothing, they stay where you have them.

Private autosaves leave the point, box and update controls available. Choose **Submit for review** when you have inspected the complete mask. Segments that are not project labels cannot be saved or submitted; paint their voxels with a project label, then remove the segment. A Slicer opened to annotate shows nothing of review, whatever your roles: the review comment, the decision controls and the review aids belong to review mode, which **Reviews** opens. There, reviewers see the decision controls once a submission is available. **Accept current mask** saves any corrections and records acceptance. **Request changes** returns feedback without saving local mask edits. For the correction time that goes with a saved mask, Slicer counts one edit for each change of the segmentation's voxels, such as a stroke, an applied tool or model result, Undo or Redo. Restoring a draft is no edit, and the time and the edits go on from those the draft was saved with.

**Next sample** at the bottom of the panel opens the [next sample that waits for you](annotation.md#organize-project-work) in the same Slicer window and mode, without submitting the open one. **Submit and next** submits the mask and then opens it. In review mode, **Accept current mask and next** and **Request changes and next** record the decision first. The dialog that follows a plain submission or decision offers **Next sample** beside **Exit Slicer** and **Keep working**. Edits that are not in the saved draft yet are saved before the sample is left; if they cannot be saved, Slicer asks before discarding them, and declining keeps the sample open. A submission, a decision or an opening that the server refuses also keeps the sample open and shows the reason. When nothing is left, the panel says **No more samples are waiting for you in this project.** and stays on the sample; after **Submit and next** or a decision and next, the same sentence comes with the choice to exit or keep working.

```text
Clear spleen on this slice.

Undo my last change.

Change spleen color to blue.
```

**Show/hide mask** hides the mask in every view until you choose it again; it changes nothing in the mask or its saved draft.

Keyboard shortcuts work while a slice view, the 3D view or the assistant panel has the keyboard, also when the panel is popped out. Each one is named in the tooltip of its control and does nothing while that control is disabled or hidden. While the cursor is in a text field, such as the prompt box, the review comment or the target label, the shortcuts are off and the keys are typed as usual. Slicer, its Segment Editor and its views use no Alt+Shift combination, so their own keys keep working.

| Shortcut | Action |
| --- | --- |
| `Alt+Shift+U` | Update |
| `Alt+Shift+S` | Submit for review |
| `Alt+Shift+N` | Next sample |
| `Alt+Shift+Enter` | Submit and next; in review mode, Accept current mask and next |
| `Alt+Shift+G` | In review mode, Accept current mask |
| `Alt+Shift+R` | In review mode, Request changes |
| `Alt+Shift+[`, `Alt+Shift+]` | Previous and next target label |
| `Alt+Shift+M` | Show or hide the mask |
| `Alt+Shift+P` | Move the cursor to the prompt box, and show the panel if it was closed |

In review mode, **Review aids** appears below the sample name for a reviewer, and **Review aids and pins** under **Sample and connection** opens the same. Both show the **MONAI Label · Review aids** dock in a tab beside Slicer's module panel. Until the dock is shown only the number of open pins is read, and no model runs. A Slicer opened to annotate has neither of the two and reads nothing for them. **Refresh** reads the server's current state again, and a part that cannot be read says why.

- **What changed** lists, for each label, the voxels added and removed since the revision submitted before, and the changed slices. Choosing a slice shows it in the three slice views with Slicer's crosshair on the place. **Show revision N** draws that earlier revision as a magenta outline.
- **Model** draws, in cyan, the model mask the annotation started from or a prediction kept for comparison, and lists how the submitted revision differs from it. **Run for comparison** is the only control here that starts a model: it runs as a job that **Cancel** stops, and its mask is kept for comparison only. A sample keeps the newest comparison of each model, three at most.
- **Labels** lists the project's labels with their [coverage](annotation.md#inspect-one-label-at-a-time) in the submitted revision. **Go to** shows the slice where the mask in the viewer has most of a label. Choose **Present**, **Confirmed absent** or **Uncertain** for the labels you inspected, then **Accept with coverage**. It accepts the mask in the viewer with those answers under the rules of the coverage form, in place of **Accept current mask**, and an answer that the mask contradicts is named before anything is sent.
- **Pins** lists the sample's open [pins](annotation.md#ask-for-help-and-reconcile-readings) with **Go to** and **Resolve**. **Add pin** places a comment at the centre of the selected slice view or, after **Choose in image**, at the place you click in a slice view; that click paints and places nothing, and **Esc** or the button again stops waiting for it. **Request help** flags the pin.

An outline in Slicer is read-only: a segmentation of its own that the Segment Editor and Slicer's node lists do not offer and that a saved scene does not contain. It is never part of the mask that is edited, saved as a draft or submitted. One outline is shown at a time. It stays while the dock is put away and goes when it is switched off, when another sample opens or when a new revision is submitted. The review aids have no keyboard shortcuts.

Save a Slicer scene to retain native boxes, points, scribbles, lassos and ROIs. After adapter updates, save/submit, end the session and reopen. An assistant that is instead updated in place inside a running Slicer keeps the volume, placed hints, edits and the open sample's draft state, and all its controls then run the updated code. It is not updated while a request or a draft save is in progress, and a hint that is being placed or drawn is cancelled.

For localization, name a hosted vision model of the project, for example `Add ROI for spleen between slice 70 to 80 using Astra`. ROI slice numbers are one-based and inclusive, not millimeter positions. Creating an ROI does not automatically constrain later segmentation.

## QuPath

Use the **MONAI Label** tab for chat. A selected region is processed as one crop; whole-image requests can use tiles, defaulting to 256 pixels. Outside edits are preserved.

```text
Annotate nuclei in the selected region.

Clear nuclei in the selected region.

Undo that.
```

**Automatic** uses compatible defaults or a connected hosted preset: GPT Astra, Claude Fable or Gemini, in that order. Name another model explicitly if needed. Classify native objects as project labels before mask submission; selection guides are not labels. **Save QuPath draft** preserves the native project. QuPath's own **File → Save** and **Save As** save the connected sample's draft the same way; for any other image they work as usual. The panel reports each save. When one is refused it says **QuPath draft not saved** with the reason, and a QuPath Save that failed also shows the reason in a dialog. Enable **Autosave locally** to save the native project after two seconds without object or input-hint changes. Reopening the same project restores the saved draft. If another window saved the project file, or QuPath saved it from its own prompt when an image or its window closes, automatic saving stops; saving then asks before replacing that copy, and declining saves nothing. When the saved draft is based on an older revision than the server holds, submitting and review decisions pause until you choose **Load server revision**; the objects it replaces are first kept in a file. QuPath drafts stay on the viewer machine. For the correction time that goes with a saved mask, QuPath counts one edit for each action that changes the classified objects, such as drawing, moving, reshaping, classifying or deleting one or applying a model's update, and none for a selection guide; a reopened QuPath draft goes on from the time and the edits it was saved with, and a submission by region, or of a slide's region, sends neither.

The eye button beside the input tools shows or hides the annotations without changing them. It is QuPath's own **Show annotations**, so QuPath's toolbar button and its `A` key stay in step with it.

Keyboard shortcuts work while the image or the assistant panel has the keyboard, also when the panel is popped out. Each one is named in the tooltip of its control and does nothing while that control is disabled, hidden or in a tab that is put away. While the cursor is in a text field, such as the prompt box, the review comment or the target label, the shortcuts are off and the keys are typed as usual. QuPath uses no Alt+Shift combination, so its own keys and menus keep working. After you click a button of the panel that runs something, such as **Submit annotation for review**, **Good** or **Next sample**, the keyboard goes to the image and never into a text field you did not click, so the next key is one of QuPath's or a shortcut; in the popped-out panel and in the **Review aids** window it stays with that window, in none of its fields.

| Shortcut | Action |
| --- | --- |
| `Alt+Shift+U` | Update region or Update image |
| `Alt+Shift+S` | Submit annotation for review |
| `Alt+Shift+G` | In review mode, Good |
| `Alt+Shift+R` | In review mode, Bad / needs changes |
| `Alt+Shift+N` | Next sample |
| `Alt+Shift+Enter` | Submit and next; in review mode, Good and next |
| `Alt+Shift+[`, `Alt+Shift+]` | Previous and next target label |
| `Alt+Shift+M` | Show or hide the annotations |
| `Alt+Shift+P` | Move the cursor to the prompt box, and show the panel if its tab was put away |

The status at the bottom of the panel always keeps three lines, so the controls above it stay where they are when a message arrives. A longer message ends in an ellipsis; point at it to read it whole, or read it in the conversation.

**Load prepared mask** and **Load server revision** also keep their place. Each is disabled while it has nothing to load, and its tooltip says when it can be used: the first when a generated mask was opened from My Work for the sample and is not the one on screen, the second when the draft shown is based on another revision than the server holds.

QuPath itself answers Enter, with or without other keys, by opening the properties of a selected annotation. While the panel is shown it takes `Alt+Shift+Enter` first; Enter alone stays QuPath's.

**Next sample**, at the top of the panel, opens the next sample that waits for you in the same QuPath, without the web page: the next one to annotate in an annotation session, the next one to review in a review session. The server chooses it, in the order of My Work and Reviews, and offers QuPath 2D images and whole slides only. **Submit and next** submits as **Submit annotation for review** does and then goes on; in review mode **Good and next** and **Needs changes and next** record the decision and go on. A submission or decision that is refused keeps the sample open and shows the reason. Before a sample is left its edits are saved in its QuPath draft, so they are there when it is opened again; when the draft cannot be saved, for example because another window saved the project, the panel asks **Open the next sample without these edits?** and stays on the sample unless you agree. When nothing is left the panel says **No more samples are waiting for you in this project.** and stays where it is. For a reviewer the next item can be one submitted region of an image: it opens with the region's outline selected and in view, **Good** and **Needs changes** then decide that region alone, and the other waiting regions of the same image follow without reloading it.

A QuPath opened to annotate shows nothing of review, whatever your roles: the review comment, **Good**, **Needs changes** and **Review aids** belong to review mode, which **Reviews** opens. There, **Review aids**, beside **Send prompt**, opens a window with four parts for the sample and revision on screen. Nothing is read from the server, and no model runs, before you open it. **What changed** lists, per label, the pixels added and removed since the revision submitted before, with the changed places; choosing a place shows it, and **Show the earlier revision as a read-only outline** draws that revision in dashes over the image. With the outline of a submitted region selected, it compares that region with its own earlier revision. **Compare with the model** offers the model mask the annotation started from and the predictions kept for the sample as a dotted outline, with the same per-label counts; **Run for comparison** runs a chosen model once, as a job that can be cancelled, and keeps its mask for comparison only. The server keeps the newest prediction of each model, so one that a newer run replaced is not drawn and the list is read again. **Labels** shows each label's state and pixel count with a button that shows where it is; choose **Present**, **Confirmed absent** or **Uncertain** per label and **Good with coverage** to accept the annotation on screen with those answers under the rules of the [coverage form](annotation.md#inspect-one-label-at-a-time). **Pins** lists the sample's open pins with numbers that are also drawn on the image; **Show** goes to one, **Resolve** closes it, and **Add pin** places a new one with your comment at the next click in the image. The outlines, the pin markers and the ring around a place are drawn over the image and are not objects: no draft, submission, review decision or model request contains them, and they disappear when the window closes or another sample opens. When the server holds another revision than the one on screen, or refuses a part, that part shows the reason and nothing else. The window is a tool window of QuPath that keeps its size and can be moved; a place or a region that is shown appears in the part of the image that the window leaves free. The panel's keyboard shortcuts work from this window too.

`Classify the annotated nuclei` proposes editable categories for up to 128 objects at a time, on an ordinary image. Each classified object is shown under a class of its own, such as **Nuclei: Tumor**, and you can change that class in QuPath.

Submitting saves these cell types with the annotation's revision, for the whole image or for the regions you submit. A reviewer who opens the revision in QuPath sees each cell type on its object. When the reviewer corrects an object or a class and chooses **Good**, the correction becomes the next revision with the cell types as they are then; the reviewed revision keeps its own. A cell type belongs to one object of the label map, so two classified objects of one label that touch need the same type: with different types the submission is refused and names both places. A revision holds at most 4,096 cell types. The web page does not show cell types; an edit saved there keeps the type of every object that is still there. Cell types are [exported](datasets.md#export) with their revision. Training and evaluation do not read them. Classifying cells on a whole slide is not available.

### Whole slides

A [whole slide](datasets.md#whole-slides) opens in QuPath without being downloaded. QuPath asks the server for the tiles of the area and magnification on screen, using the viewer's sign-in, and shows the pixel size when the file records one. Tiles sent to the viewer are re-encoded as JPEG for display only. Model input never comes from these tiles: models read the region's pixels from the stored file at full resolution, and the label map covers the region only. The saved QuPath project holds the slide's identifier, not the server address or a credential, so it shows the slide only when opened from the MONAI Label web page. Slicer and OHIF do not open whole slides.

A whole slide is annotated, submitted and reviewed one region at a time. Draw a box or area of at most 16,777,216 pixels, the limit of an ordinary image, select it and ask for an annotation or press **Update region**; a request without a selection is refused, because the whole slide is never sent to a model. The proposal appears inside the outline and everything outside it is kept. Correct the objects, select the outline and choose **Submit annotation for review**: the labels inside that outline are submitted as one region, and regions with a proposal that has not been submitted yet are submitted with it. An outline with labels drawn by hand is submitted the same way. Regions of one slide may not overlap; to revise a submitted region, edit inside its outline and submit it again.

An area larger than one region is annotated in tiles. Draw a rectangle without a class around it, select it and choose **Update region**: the server annotates the area for the target label with the selected model as one job, in tiles of 256 pixels that keep their middle 192 by 192 pixels, as for an ordinary image. The status line shows the tile and region in progress, and **Cancel job** stops the job; a cancelled or failed job changes nothing. The result is a few regions of at most 4,096 pixels per side, each with its own outline and its own object per label. What reaches a border of a region is joined in one more object per label, so nothing is cut or counted twice at a border between two tiles or two regions. Nothing is submitted by this: correct the objects and choose **Submit annotation for review**, which submits the regions like regions annotated one at a time. Undo removes the result together with what Submit would have sent. One request annotates at most 4,096 tiles, for example 12,288 by 12,288 pixels; a larger area is refused with its size before anything is sent, so annotate it in parts. An area is also refused when it already holds annotations or outlines, when it overlaps a submitted region, when the selection is not a rectangle, and for a model that needs points or a box, such as SAM 2.1, or that reads volumes. A typed request with such a selection starts nothing and says to use **Update region**. Before tiles go to a model outside the server, QuPath asks **Send tiles of this slide to a remote model?** with their number and the model's name, and nothing is sent unless you agree.

**Load submitted regions** shows the regions held by the server at their current revision, up to 16 at a time, each with its outline and name. It runs by itself when the slide opens with no labels drawn on it. Objects it replaces are first kept in a file that QuPath can import. A region that a colleague revised is not overwritten: submitting it is refused until the newer revision is loaded.

A reviewer selects the outline of a loaded region and chooses **Good** or **Needs changes**. The decision applies to that region's submitted revision, so it is refused while the labels shown inside the outline differ from it. To accept a region as corrected, edit the objects inside its outline, select the outline and choose **Good with corrections**. The labels shown inside the outline become the next revision of that region, which records the revision it corrects and the reviewer who made it, and Good is recorded on it. With nothing changed, Good is recorded on the submitted revision. A correction is refused, and the objects stay on screen, when the region has a newer revision on the server or a colleague's decision arrived meanwhile; **Load submitted regions** then shows the newer revision and keeps a copy of the objects it replaces. A reviewer without annotation access can open a slide once one of its regions is submitted.

**Next sample** treats a slide as it treats an image. For a reviewer the next item is one submitted region: the region is loaded, selected and brought into view, on the open slide or on another one, and **Good and next** decides the selected region. For an annotator **Submit and next** submits the regions as **Submit annotation for review** does and goes on to the next sample when all of them were accepted. In **Review aids** a slide has **What changed** for the selected region and **Pins**, placed on the full-resolution grid; it has no model comparison and no label coverage, because a slide has no label map of its own.

## OHIF

Saved masks load automatically. A failed load offers Retry and blocks submission. Use native tools or chat for slice edits, Undo/Redo and submission. When a model's result changes nothing on the image shown, the viewer shows the image that holds the most of it and marks the place with a ring; a result that changes the image shown moves nothing. A result with nothing in it is reported as one: for a single image, the panel says to move to an image that shows the label or to ask for all slices. **Return to workspace** reuses the launch page. On small screens the side panels start collapsed. The segments under **Manual editing** are the project's labels, so OHIF's **Add Segment** is not offered there, and a label added while the sample is open, such as the first one of a project by a model run, names and colors its segment at once. Pointing at a segment shows OHIF's figures for it, such as its volume and mean value. They are measured once the whole series has loaded, and again a moment after each change. For the correction time that goes with a saved mask, OHIF counts one edit for each stroke or result of a labelmap tool, each Undo or Redo, each model update that changes the mask and each clear by the assistant, but none for a segment deleted from OHIF's segment list. Restoring a draft is no edit, and the time and the edits go on from those the draft was saved with.

The panel keeps its heading, the status line, the prompt box and the buttons under it where they are, and in review mode the decision under **Review annotation** as well. What is between them scrolls as one part, which opens at its top: the annotation guide, the conversation and, in review mode, the model with its tools and **Review aids**. The status line above the prompt box says what a job or a review aid is doing. While a job runs, **Cancel job** appears beside the microphone button and nothing else moves.

**Review annotation** and **Review aids** belong to review mode. Annotation mode shows neither, whoever is signed in and whatever the sample holds: there you annotate and submit for review, nothing is read for a review, and the assistant records no review decision. To decide on a submission or to use the review aids, open the sample from **Reviews**. To submit with coverage answers, use the [coverage form](annotation.md#inspect-one-label-at-a-time) of the workspace. [Pins](annotation.md#ask-for-help-and-reconcile-readings) stay available in the workspace under **Datasets → Sample actions → Pin a location** and **My Work → Pins and requests**.

**Next sample** at the bottom of the panel opens the [next sample that waits for you](annotation.md#organize-project-work) in the same tab and mode, without submitting the one on screen. **Submit and next** submits the mask and then opens it. In review mode, **Good and next** and **Needs changes and next** record the decision first. The message shown after a submission or a decision offers **Next sample** too. Before leaving a sample the viewer waits up to ten seconds for the last draft save, and the browser asks before leaving edits that are still unsaved. A submission or decision that fails keeps the sample open. When nothing is left, the viewer says **No more samples are waiting for you in this project.** and stays on the sample.

The eye button in the panel heading shows or hides the mask without changing it, and the arrows beside **Target label** step through the labels of the selected model. The panel's controls have keyboard shortcuts, shown in each tooltip:

| Shortcut | Action |
| --- | --- |
| `Alt+Shift+U` | Update |
| `Alt+Shift+S` | Submit for review |
| `Alt+Shift+G` | In review mode, Good |
| `Alt+Shift+R` | In review mode, Bad / needs changes |
| `Alt+Shift+N` | Next sample |
| `Alt+Shift+Enter` | Submit and next; in review mode, Good and next |
| `Alt+Shift+[`, `Alt+Shift+]` | Previous and next target label |
| `Alt+Shift+M` | Show or hide the mask |
| `Alt+Shift+P` | Move the cursor to the prompt box |

These are OHIF hotkeys. **Preferences** lists them as **MONAI Label · …** beside OHIF's own and lets you change the keys; the tooltips follow. A shortcut presses its control, so it does nothing while the control is disabled or not shown, as the decisions are in annotation mode, while **Review annotation** is folded, while the side panel is closed or while a dialog is open. From **Manual editing** a shortcut brings the **Assistant** tab forward first, except for showing or hiding the mask. The shortcuts also work from the panel's own fields, where typing is never taken; on macOS, where Option types a character, click the image first. In the prompt box, **Ctrl+Enter** sends.

In review mode, **Review aids** is a folded section of the panel. Nothing is read and no model runs until you open it, and opening it again reads the server's current state. Opening it also brings it to the top of the part of the panel that scrolls. A part that cannot be read says why.

- **What changed** lists, for each label, the voxels added and removed since the revision submitted before, with a button for every changed slice. A list of more than eight rows of slices scrolls in a box of its own, which is never higher than the part of the panel that scrolls. **Show revision N** draws that earlier revision as a yellow outline.
- **Compare with the model** draws, in cyan, the model mask the annotation started from or a stored comparison, and lists how the submitted revision differs from it. **Run for comparison** is the only control here that starts a model: it runs as a job, and its mask is kept for comparison only. A sample keeps the newest comparison of each model, three at most.
- **Labels** lists the project's labels with their [coverage](annotation.md#inspect-one-label-at-a-time) in the submitted revision. **Go to** shows the slice where the mask in the viewer has most of a label. Choose **Present**, **Confirmed absent** or **Uncertain** for the labels you inspected, then **Good with coverage**. It accepts the mask in the viewer with those answers under the rules of the coverage form, in place of **Good**, and an answer that the mask contradicts is named before anything is sent.
- **Pins** lists the sample's open [pins](annotation.md#ask-for-help-and-reconcile-readings) with **Go to** and **Resolve**. **Add pin** places a comment at the centre of the slice shown or, after **Choose in image**, at the place you click; that click draws and edits nothing. **Request help** flags the pin.

An outline is read-only. It is a layer of its own, listed as **Comparison (read-only)** under **Manual editing**, where choosing it leaves the tools on the **MONAI Label** mask. It is never part of the mask that is edited, saved as a draft or submitted. One outline is shown at a time, and closing the section removes it. A jump marks its place with a ring that follows the image and goes when another slice is shown or after a few seconds.

Choose **OHIF** on a 3D sample. For a NIfTI volume, first use creates a cached Secondary Capture viewing series with synthetic identifiers and modality OT; no DICOM server is required. Annotations map back to the original NIfTI grid. Values outside the signed 16-bit range and non-integer values are quantized with rescale metadata in the viewing copy. The copy opens in the soft-tissue window, centre 40 and width 400, when the volume reads as CT in Hounsfield units, that is whole numbers from −900 or below up to 200 or above; any other volume opens on the range between the 0.5th and the 99.5th percentile of its values. The volume must be scalar 3D with orthogonal voxel axes, including oblique rotations; sheared grids need external resampling or Slicer. An imported DICOM series is [served from its workspace copy](datasets.md#import-from-a-dicom-server).

## CVAT

Requires Docker Compose and FFmpeg. See [video annotation](video.md) for import, box/polygon tracking, [pixel masks](video.md#pixel-masks) edited with CVAT's brush, draft saving and review. Managed CVAT uses the workspace sign-in. Saved drafts and submitted review revisions are separate.

The panel beside CVAT has the same [keyboard shortcuts](video.md#keyboard-shortcuts) as the other viewers, and they also work while the keyboard is in CVAT. **Hide annotations** in the page header shows the video without the shapes drawn on it. While CVAT starts, the waiting tab [lists the steps](video.md#installation-and-launch) as they run.

**Next sample** and **Submit and next** [open the next sample that waits for you](video.md#go-on-to-the-next-sample) in the same tab; review mode has **Accept and next** and **Request changes and next**, for the whole video or for one of its frame ranges. In review mode only, [**Review aids**](video.md#review-aids) shows what the submitted revision changed, the model results it was drawn from, the labels it shows and the video's pins, and draws the earlier revision or a model result over the video for comparison only.

## Colors

Project colors are shared across viewers. New anatomical labels use Slicer's palette; manual overrides are preserved. See [palette source and license](../packages/core/src/monailabel/core/resources/README.md).

## Provisioning and platforms

```bash
uv run monailabel viewer slicer
uv run monailabel viewer qupath
uv run monailabel viewer ohif
uv run monailabel viewer cvat
export MONAILABEL_SLICER_EXECUTABLE=/path/to/Slicer
```

Tools cache under `workspace/.cache/tools/`; override with `MONAILABEL_TOOLS_DIR`. Standalone CLI provisioning uses the OS user cache and prepares the viewer without opening a sample. Browser desktops read the viewers' bridge files from a copy in the cache's `desktop` folder, one `bridges-…` folder for each build of the server; a server that stages a new one removes those of earlier builds that no desktop is using.

OHIF's first build needs Git and internet access. It uses Node.js 24 or later with Corepack from `PATH`, or else the one beside the server's Python interpreter, where `./setup.sh` links it. Otherwise it downloads the pinned [Node.js 24.24.0](https://nodejs.org/dist/v24.24.0/) release for Linux x86_64 or ARM64, verifies its checksum and keeps it in the tools cache. On other platforms, install Node.js 24 or later with Corepack. Corepack resolves the pnpm version declared by the pinned checkout. `MONAILABEL_OHIF_DIST` selects an existing build and needs neither Node.js nor Git. Linux is supported; other platforms are on the [roadmap](roadmap.md).

## Interactive segmentation

nnInteractive segments prompted objects in CT/MRI volumes. MedSAM2 propagates a seed slice through a medical volume; SAM 2.1 handles 2D images and single slices. These models need user points or a box to identify the object; nnInteractive also accepts scribbles and lassos.

### Setup

First use downloads the model: about 411 MB for nnInteractive or 156 MB for each SAM model. nnInteractive also installs its pinned inference environment. `MONAILABEL_MODELS_DIR` overrides the cache.

### Radiology

Open an image in Slicer or OHIF and send:

```text
Start nnInteractive for spleen.
```

Choose a **Model** and select or type a **Target label**. The Model menu separates radiology, interactive and vision-language models, followed by Trained models. Only compatible, nonempty groups appear; headings cannot be selected. A model that was trained more than once is listed once: **Version** below it lists its versions, newest first, with the day each was trained, and the newest annotates until you choose another. Each label is shown with its color: the project's, or the standard color that a name of the model gets when it becomes a label. Slicer and QuPath draw the color beside every name in the list; OHIF and the video editor, whose list is the browser's own, draw it beside the field for the label named there. The selected model determines which input tools are shown. The toolbar uses icons with tooltips. Choose **+ Point** to mark tissue to include, **− Point** to exclude tissue, or **Box** to draw around it. Slicer boxes use two opposite-corner clicks; OHIF boxes use a drag. Points and box handles remain editable. Selecting a model does not start drawing until you choose a tool. Point mode stays active while scrolling between slices.

Use **▶ Update slice** or choose **Update volume** from its arrow menu. SAM 2.1 supports only **Update slice**. In Slicer, the colored **Slice view** icon opens a menu for Red, Yellow or Green view and sits before the input tools; separators keep the view selector, tools and Update action distinct. When a model offers more tools than the panel at its narrowest has room for beside Update, as nnInteractive does, Update sits below them. nnInteractive combines points across slices and one slice box, and takes the points before the scribbles and lassos. If an object marked with a point is missing after you add a scribble or lasso on another object, mark it with a scribble instead. MedSAM2/SAM use hints on the selected seed slice. A selected box resolves multiple matching boxes. Inspect the result, adjust hints, and press **Update** again. Each update replays the current hints; it does not use an unsaved mask as an additional model prompt.

For a model that accepts them, such as nnInteractive, OHIF also shows **+ Scribble**, **− Scribble** and **Lasso**. Drag over tissue to include or to exclude, or drag around a region; a lasso closes when you release the mouse. A stroke stays on the slice where it was drawn and belongs to the target label, like points and boxes. Include scribbles are green, exclude scribbles red and lassos dashed amber, so none is mistaken for the mask. Drag a stroke to reshape it, or click it and press **Backspace**, with the cursor outside a text field, to remove it. Each stroke is sent as at most 256 points, and a longer one is thinned evenly. A target with strokes needs a box, a lasso, a positive point or an include scribble before an update, and a model that does not accept strokes refuses to update a target that has them. In chat, `Switch to scribble.`, `Switch to exclude scribble.` and `Draw a lasso.` choose the tool; the clear phrases below remove strokes as they remove points.

Slicer shows the same three tools for such a model. Choose one and drag in the selected slice view. The tool stays active for further strokes, also on another slice, until you click it again or press **Esc**; choosing it puts down an active Segment Editor effect, so a drag draws a hint and paints nothing, and choosing an effect, another slice view or a Slicer mouse mode, such as placing a markup or adjusting window and level, puts the stroke tool down. A stroke is a Slicer markups curve on the slice where it was drawn and belongs to the target label: include scribbles are green, exclude scribbles red and lassos amber outlines without a fill. Drag one of its control points to reshape it, also while a stroke tool is active, or delete the curve in Slicer to remove it. A stroke that leaves the image follows its edge, and a lasso that encloses no area is not kept. Each stroke is sent as at most 256 points and one update as at most 4,096; longer strokes are reduced to the points that keep their shape.

Switch **Target label** to annotate another label. Each label retains its own hints across slices; only the active label’s hints are shown, while all masks stay visible. Update changes only the active label and preserves other labels.

Click the active input tool again, press **Esc**, or say “Stop interaction mode” to stop drawing and retain hints and masks. Models without interactive inputs keep the view and Update controls. Switching models preserves hints; only interactive models use them during inference. These chat controls also work:

```text
Switch to negative points.

Draw a spleen box.

Clear negative points on this slice.

Clear all spatial hints.

Stop interaction mode.
```

Clearing hints does not erase segmentation. Changing hints, the source slice, the image or the mask during inference prevents the stale result from being applied. Press **Update** again after editing. Save a Slicer scene to retain hints; OHIF hints last for the session.

Use `Start MedSAM2 for spleen.` for volume propagation, or `Start SAM 2.1 for spleen.` for a selected slice. Prompts can also run inference directly: `Segment spleen in the whole volume with nnInteractive.`

### Pathology and other 2D images

In QuPath, choose SAM 2.1 and a target label, then add positive/negative points or drag a box around one object. Use **Update image**, or select a region and use **Update region**. You can also start drawing through chat:

```text
Start SAM 2.1 for nucleus.
```

Hints are kept separately for each target and saved with the QuPath draft. “Clear all input points and boxes” removes hints without deleting annotation objects. SAM 2.1 annotates one object at a time; it does not perform automatic whole-slide nuclei detection.

### Video

In CVAT the same points and boxes drive **Update frame** and **Track range**; see [video annotation](video.md#assistant-prompts).

### Provenance and execution limits

| Model | Checkpoint |
| --- | --- |
| SAM 2.1 tiny | [facebook/sam2.1-hiera-tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5) |
| nnInteractive v1.0 | [MIC-DKFZ/nnInteractive](https://huggingface.co/MIC-DKFZ/nnInteractive/tree/3f308d751c00644e4fde6f09c600264b393b21b5/nnInteractive_v1.0) |
| MedSAM2 | [wanglab/MedSAM2](https://huggingface.co/wanglab/MedSAM2/tree/e4a6f35edd7e091619cbc0750f462f1574e23955), `MedSAM2_latest.pt` |

Weight terms are listed under [hosted presets](providers.md#hosted-presets); runtime/configuration sources and licenses are recorded in [third-party notices](../THIRD_PARTY_NOTICES.md). SAM 2.1 and MedSAM2 can be [fine-tuned and scored from box prompts](providers.md#sam-21-and-medsam2-fine-tuning); nnInteractive is inference only and cannot be scored. Evaluation without spatial prompts is unsupported for these models.

## Voice input

The microphone button, **Use microphone**, transcribes into the prompt box; inspect and send it manually. **Read replies** enables spoken responses. Recognition uses the browser's speech service and may send audio to that provider. MONAI Label stores prompt text, not microphone audio. Unsupported browsers retain typing.

In remote Slicer and QuPath, click the viewer's prompt box, then open **Dictate a prompt** (microphone icon) in the left browser-desktop toolbar. Choose **Use microphone**, speak, and review the transcript. **Insert into viewer** pastes it at the cursor; use the viewer's Send button when ready. OHIF has a microphone button beside the assistant's Send button. All use the microphone on your browser device.

Safari requires Siri and microphone/speech permission. See [browser support](https://developer.mozilla.org/en-US/docs/Web/API/SpeechRecognition) and [WebKit setup](https://webkit.org/blog/11648/new-webkit-features-in-safari-14-1/).

Over a network, voice input needs [HTTPS with a trusted certificate](security.md#https). Test microphones and touch behavior on the target device.
