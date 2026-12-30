# Project agents

[Project overview](assets/overview.png) · [Agents page](assets/agents.png) · [One run of New label](assets/agent-run.png) · [Case selection](assets/selection.png) · [Generate masks](assets/prepare.png) · [Choose masks](assets/generated-masks.png) · [Reviewed release](assets/release.png) · [New label](assets/new-label.png) · [Mask check](assets/mask-check.png)

The project overview shows actions relevant to the current data and your role. A new project starts with import. Once work is underway, the first action prioritizes current drafts, assignments, requested changes and pending reviews.

Managers can preview and run project agents. Annotators can generate masks for eligible cases, including their own assignments. Annotators and reviewers can request suggestions for their own saved volume edits. The workspace assistant can open the same previews through the typed `plan_agent` tool. You can also use the controls without a chat model.

The project agents follow fixed rules, run AI models and wait for people: no language model chooses their steps, and the chat assistant, the one place where a language model chooses a tool, only opens the same previews for a person to confirm.

| Agent | Output | User decision |
| --- | --- | --- |
| Dataset discovery | Series shortlist with exclusions by patient | Confirm the series to import |
| Case selection | Ranked cases with reasons and prediction counts | Choose cases, assign work or generate masks |
| Batch segmentation | Generated masks and shape checks. For a label that no local model segments, first masks of volumes that a hosted vision model helps make | Inspect and edit in a viewer or send selected masks to pending review |
| Mask check | A vision model's advice on generated masks, slice by slice. On request, a local model's correction of the flagged slices as a new generated mask | Decide where to look first; inspect, edit and send masks yourself |
| Correction assistant | Suggested changes on neighboring slices | Choose slices, inspect the update or undo it |
| Second read | Areas of disagreement with another model | Record the review decision |
| Learning advisor | Eligible groups, new references and evaluation results | Configure a run or inspect regressions |
| New label | For one label, every step from its first annotations to a trained local model with its score on held-out cases. It takes them by itself once a manager has started it, and leaves the choice of a model to people | Confirm Start and review the masks. Approve the vision model and endpoint before sending images |

## The Agents page

[**Agents**](assets/agents.png) in the navigation shows what the agents of the open project are doing, for everyone who works in it. An **agent** does one kind of work in one stage. A **run** is an agent at work on something. A **handoff** is where a run needs a person. The number beside **Agents** counts the runs that are not finished.

The page has three parts:

- **Running now** has one row for each run that is not finished: the agent and what it works on, its state, how far it is, and the one button for what it needs from you. A row of New label also names its round and marks the stage it is in.
- **Agents** is what the project can start, in the order of the work. **New label** stands over the four stages as the autopilot, because it takes one label through all of them. Each card says in a line what the agent does, then what it would work on with its start button, or what it needs before it can be started. While a run of the agent is under way the card shows that run.
- **Finished runs** lists the latest eight with their result, when they ended and who started them. **Activity** stays the log of all jobs.

| Stage | Agents |
| --- | --- |
| Data | Dataset discovery, Case selection |
| Annotation | Batch segmentation, Correction assistant |
| Quality | Mask check, Second read |
| Learning | Learning advisor |

Every run, step and case says how it stands in the same few words, each with one colour: grey for what has not started, teal for **Working** with its percent, amber for **Waiting** with whom it waits for, red for **Stopped**, **Failed**, **Cancelled** and **Interrupted**, and green for **Done**.

The page follows the project as it changes, so work under way moves without a reload. Its address names what is open, and a link with that address opens the page there: `/agents` is the list, `/agents?agent=prepare` an agent, `/agents?agent=label-1` the run of New label for the label with ID 1, and `/agents?agent=run-<job ID>` one job. **Agents** in the navigation always opens the list.

### One run of New label

A row of New label, or its line under **Finished runs**, opens [the run of that label](assets/agent-run.png). From top to bottom it shows:

- The label with its state, and one line of facts: when it started, its round, under whom it goes on, and the model that makes its masks where the route names one. Managers can change settings, stop or resume the run, or delete it.
- One banner for what the run needs. It names who it waits for and carries the button that fits you: **Inspect 3 masks** opens My Work with the generated masks you can inspect, **Review 2 cases** opens Reviews, and a manager gets **Confirm** with the step that waits for them, which opens the dialog on it. A generated mask that someone has saved edits to still waits for a person, but My Work lists it as that person's saved edit, so the banner and the run's row say how many those are: “5 generated masks wait for a person · 2 with saved edits”. While work is under way the banner shows its progress and links to the job. A stopped run says why. A run that waits for nothing says how the label and its latest version stand in one line, such as “Done · every case is accepted · Spleen local model v2 scored 0.857 (needs 0.85)”; the version's number is named when the label has more than one.
- The round by stage: the steps of Data, Annotation, Quality and Learning with their marks and a caption under the step that counts something, and a line that says when the round repeats.
- Five parts, which the address keeps as `&tab=`:

| Part | Shows |
| --- | --- |
| **Overview** | The cases by state, the local model with the held-out score of each version against the Dice that is needed, the rules of this run, what happened lately, who the run waits for and what it made. The latest log lines of work under way stand above them |
| **Cases** | Every case of the label with its place in training, its state, the model its mask came from and who has it, with filters that count what they keep. The cases that wait for a person come first and the accepted ones last. A case opens in a viewer from its row |
| **Model** | The scores by version, each version with its training groups, its comparison beside the specialist's score, where the specialist has one of its own, or the closeness of the first annotations, and whether the latest version meets what the run asks of a local model. Which model is used is chosen under **Models** |
| **Activity** | Steps, jobs, held steps and acceptances by round. Earlier acceptances appear under **Before this run**. Image sharing for this label is listed separately, including manual requests |
| **Settings** | The settings as they are saved, in four groups, and **Change settings**, which opens the [dialog](#take-a-label-from-first-annotations-to-a-local-model) on them |

A step is still previewed and confirmed in the dialog. The parts beside **Overview**, the switch and the settings are a manager's. Every other member reads the state, the banner with the button that leads to their own work, the round, the cases by state, how the latest version stands and what the run made.

The run excludes evaluation-only references from case counts and acceptance history. The **Cases** card shows how many cases were accepted before the run began. The accepted count in **Run summary** opens all accepted cases in the run. **Images sent since start** counts images sent for the label since the run began, including manual requests. When a cumulative count covers requests both before and after the start, **Activity** shows the all-time total and date range instead of estimating a count for the run.

#### Change the batch size

Choose **Change batch size** in **Overview → Rules of this run** or on the run’s **Settings** tab. Set **Cases per batch** to a number from 1 to 100 and choose **Save batch size**. Each volume counts as one case. With 40 eligible volumes and a batch size of 10, expect about four rounds. A batch may be smaller when fewer cases are available. The change applies to this label’s next batch and later rounds. Masks already waiting for review stay in the queue.

For a new run, enter **Cases per batch** in the main **New label** form, review the preview and choose **Start New label**. The default is 5. Start saves the batch size and any changes in **Advanced** together with the run. For one batch only, select **First annotations** and enter a number in **Cases**. **Minimum accepted held-out groups for evaluation** controls when a comparison can run and has no effect on batch size.

#### Stop, resume or delete a run

Open the run as a project manager and confirm the action at the top of the page.

- **Stop run** cancels this run’s queued and running jobs and prevents new steps. You can still inspect masks and review submissions. Jobs started separately keep running.
- **Resume run** restores the previous mode. Automatic runs continue under the manager who resumes them, subject to the saved approvals. Manual runs wait for confirmation of each step. Find a stopped run under **Finished runs** or **Agents → New label**.
- **Delete run** cancels its jobs and removes the run, its settings, automatic approvals and step history. The project keeps its label, images, masks, drafts, reviews, job records, training setup, split and trained models. Starting again creates a new training setup and uses existing annotations and pending masks.

### One agent

The name of an agent opens its page. It answers five questions: **Does**, **Works on**, **Produces**, **Needs** and **Sends out**, the last one for what leaves this server. Beside them are **Start**, or the reason it cannot be started here, such as that only a manager starts it or that no hosted vision model is set up, and where New label uses the agent in its round. What is missing is listed under **Needs** with a link to the page that has it: **Batch segmentation** in a project without a model that can segment its cases links to **Models**. Under them are the agent's latest result and its runs.

**Case selection** also shows the latest ranking with its assign buttons, and **Mask check** offers **Check generated masks**, which checks every generated mask that waits unchanged. The page of **New label** lists the labels it was started for.

### One job

A run of any other agent is one job. Its row, and **Open** in a table of runs, open the job: the agent and what it works on, who started it and when, its state with the progress while it works, what it produced with **View results**, the latest log lines, and **Cancel** for an account that may cancel it.

### From Overview and My Work

**Overview → Project agents** shows the runs that are not finished with the same rows, and under them the short list of the agents that can be used now. Each name opens the Agents page there. **My Work** is your own queue: generated masks to inspect and send, assignments, reviews and saved edits. Where its masks or pending reviews come from New label, one line over them names the label, says what New label does once they are reviewed, and leads to the Agents page.

## Open a preview from chat

Try one prompt at a time in an open project. Confirm the proposed scope and model in the dialog. The same controls are available if the assistant is offline or misunderstands the request.

A prompt that asks to generate masks opens **Generate masks** with what it names filled in: the labels, the number of cases and the model. A label need not be in the project yet. The assistant does not ask you to add it first or which cases to take. The dialog chooses the cases, says which names are new, and makes them labels only when you confirm. When the prompt names no model, the assistant chooses none and the reply says to choose it in the dialog. A model that the project does not have is said in the reply and left for you to choose.

> Help me find CT series to import from our DICOM archive.

> Preview ranking three cases by disagreement and diversity.

> Generate masks for two cases. Let me choose the model before running.

> Generate masks of liver for two cases with VISTA3D.

> Generate masks of spleen and liver in three cases.

> Preview a second read of submitted masks.

> Suggest edits on nearby slices using my saved changes.

> Check whether we are ready to train.

> Show me which reviewed cases are ready to release.

> Open New label for spleen.

## Find data

In a new project choose **Find series**. With an existing archive use **Dataset discovery**, or open **Datasets → Import from DICOM server**. An administrator can [add a DICOMweb server](datasets.md#import-from-a-dicom-server). Keep credentials and patient identifiers in the connection and search forms.

Set modality and other search filters, choose the maximum patient count and click **Suggest series**. The shortlist prefers the most recent study and then the series with more instances for each patient ID. It excludes unsupported series, missing patient IDs, duplicate series and previously imported series. Check the exclusion counts, any truncated search warning and the patient grouping. The suggestion uses only returned metadata. Confirm the selected series before importing.

## Select cases

Choose **Rank cases** under **Agents → Case selection** or in **Overview → Project agents**. The default uses local appearance features. The preview reports eligible cases, patient or slide groups, targets, exclusions and the prediction count. With a trained model, the model's own validation split stays protected. You may choose an additional training setup to exclude its validation groups. Evaluation-only groups and connected copies are excluded. Assignments, pending proposals, active annotation jobs, private drafts and independent readings also affect availability.

| Method | What determines the ranking |
| --- | --- |
| Representative + diverse | Nearby cases in a normalized intensity descriptor space establish typicality, measured as in [TypiClust](https://arxiv.org/abs/2202.02794): the inverse of the mean distance to the 20 nearest cases. Later picks also favor distance from prior picks. |
| Cold start | Combine typicality and image detail using a reconstruction residual from two local grid scales. The balance depends on the requested count and rank correlation, inspired by [CSCS](https://arxiv.org/html/2606.20765v1). |
| Label disagreement | Compare two automatic masks using one minus Dice for each label. Report the most divergent label and the source K slice with the most differing voxels. Two empty masks can share a miss. |
| Disagreement + diversity | Combine label disagreement with distance from earlier selections. |
| Effort-aware selection | Apply a bounded adjustment based on the median time of the five closest accepted corrections by image size, including any ties. With three or four observations it uses all of them. With fewer than three timed cases of that type the method falls back to disagreement and diversity. |
| Regional entropy | A trained MONAI U-Net scores local uncertainty globally and by label. Alternate class-specific draws and global draws, with a seeded schedule inspired by [ClaSP PE](https://arxiv.org/abs/2601.13677). |
| Whole-image disagreement | Rank by the fraction of pixels or voxels where two predictions differ across the full image. |
| Random | A seeded, group-aware baseline. |

Cold start and regional entropy are experimental whole-case adaptations. The former uses local intensity descriptors. The latter uses a peak pooled region to score an entire case. Their ranking scores do not establish accuracy or expected time savings. Compare selections against a random baseline on your own held-out data.

A two-model ranking runs both models on **every eligible sample**, even when requesting only one result. Check the preview before running. Remote models require confirmation and may incur charges. Model-free strategies make no inference calls. A ranking returns at most one sample per connected group.

Under [**Agents → Case selection → Ranked cases**](assets/ranked-cases.png), open the case marked **Start here**. For a batch of three, take the first three available cases in order. **Why this order?** explains the method and shows diversity values when available.

With **Representative + diverse**, rank 1 is the most typical eligible image. Each later pick balances typicality with visual variety. Diversity measures the distance to the most similar earlier pick. A higher value means the image looks less like its closest match. The comparison set changes at each step, so sorting by diversity alone loses the intended order. Rank 1 has no comparison.

Open a viewer or choose **Assign** on a case. **Assign all** and **Generate masks** apply to the available cases in the list. As cases become unavailable, the remaining cases keep their original ranks. **Up next** marks the first available case when rank 1 has left the list. The server rechecks eligibility before committing an assignment. Choose **Rank again** for a new selection. Ranking leaves annotations and review decisions unchanged.

## Inspect and correct

Choose [**Generate masks**](assets/prepare.png) in **Overview** or under **Agents → Batch segmentation**. Choose an automatic model; the dialog opens on the project's default model when it can run on the selected cases. A model that was trained more than once is listed once, with **Version** below it, the newest unless you choose another. Name what to segment under **Labels**: type the names, separated by commas, or pick them from the list under the field. Each name in the list stands behind the color it is drawn in: the project's color for a label it has, and the standard anatomy color for a name that would become one. For a pretrained model such as VISTA3D or TotalSegmentator the list holds everything the model segments, so a project that has images and no label yet can start here. A name that is new to the project becomes one of its labels when you confirm the run, with that model as the label's default, and the preview says which names are new; a preview adds nothing. Left empty, the field means every label of the project that the model segments. A model trained in the project segments only the labels it was trained on, and a name beyond what the chosen model segments is refused by name. The preview estimates how many predictions the run will make. Confirm **Generate masks** to run the model and check each result for shape issues. The check reads each label slice by slice along the volume's K axis; a 2D image is one slice. It flags a slice without the label between slices that have it, a slice where the label is in several disconnected regions or encloses a gap, a label that covers at least 90% of a slice, and a slice whose area is at most half, or at least twice, that of both the slice before it and the slice after it. A label narrows towards its first and last slices, so the change of area there is not flagged, and a slice is not flagged for being larger than one of those two. A change that lasts for several slices is in line with one neighbor and is not flagged either. Check flagged areas in context. A label can be absent or disconnected. Each mask shows how many shape flags were found and lists the first five for each label. After the mask is submitted, **Reviews → Check mask** [lists the same flags](annotation.md#check-mask-quality) for the reviewer.

In [**My Work → Generated masks**](assets/generated-masks.png), choose **Slicer**, **OHIF** or **QuPath** on a case to inspect or edit its mask. The viewer loads the generated mask when the revision matches and it is safe to load. Check the result, edit if needed and submit in the viewer. A mask with saved edits stays in the same row; [restore those edits](viewers.md#recover-a-mask-draft) in the viewer to submit them.

To submit unchanged masks together, select up to 100, choose **Send to pending review**, check the cases and flags and confirm. Only the selected masks move to **Reviews**, each as a pending revision. This step reuses the predictions. A reviewer still decides whether to accept each submission.

To repeat a correction on a volume, wait for the save to finish and close the viewer. **More options → Suggest edits on nearby slices** compares a saved edit on a zero-based source K slice to its starting proposal or submitted annotation. Choose the slice you edited. It suggests additions and removals near the boundary on up to four slices on each side. It skips modified neighboring slices, other labels and changes that would erase an entire slice of the label. This is a local geometric suggestion without image registration. Review the cropped overlays, choose slices and update only your private draft. In **Saved edits updated**, tick **Undo this update** before **Done** to revert it; the option ends when the dialog closes. Reopen the viewer and restore the updated mask before submitting. Another save, submission or account change can invalidate the preview.

**Second read** compares an automatic model with an existing whole-image submission. Prioritize large disagreements, check the highlighted source slice in the viewer and record the decision in **Reviews**. This comparison cannot certify a mask, change a decision or replace an independent human reading.

### Make the first masks of a label with a hosted vision model

For a label that no local model in the project segments, **Generate masks** can ask a [hosted vision model](providers.md#bring-your-own-vision-model) to help with volumes. When only volumes are selected, the project's hosted vision models are listed under **Model**, marked **first annotation**. Choose one, then name one **Label**, which can be new to the project. A first annotation is made for one label at a time, for volumes that have no annotation yet. The same cases are eligible as for any generated mask, so evaluation-only cases and the validation groups of a chosen training setup are never sent. The workspace assistant can open the dialog. It does not start a first annotation: a person chooses the hosted model and approves the preview.

The hosted model is shown single K slices of each case. It first sees 8 evenly spaced slices, and the 8 between them when none of the first shows the label. It then gives the label's box on 3 slices inside what it found: the middle and the quarter points. A local model on the server draws the volume's mask from each box, and a voxel is kept when most of those runs marked it. The local model is MedSAM2, or nnInteractive when the project has no MedSAM2.

**Advanced options** holds the other choices. **Local model** chooses between MedSAM2 and nnInteractive. **Method → Outline every slice** asks the hosted model to outline the label on every slice between the nearest slices where it did not see it. Its outlines are the mask, no local model is used, and it sends many more images.

The preview states, before anything is sent, the number of cases, the largest number of images that can leave the server, the hosted model and the host that receives them, the label, and the local model that draws the mask with the terms of its weights. MedSAM2 weights are for research and education only, and nnInteractive weights are for noncommercial use. Each image is one whole slice, windowed for display, without a file name or identifier. The label's name and its note from the annotation guide go with it. Tick the approval to run. The run is refused when the cases, either model, the label or the project changed after the preview. It never sends more images than the preview stated, and one run sends at most 5,000 images.

Each result is a generated mask in **My Work → Generated masks**. Its row names the model that drew the pixels and says how the mask was made: the hosted model, the slices whose boxes were used and how many images of the case were sent to which host. Inspect, edit, check and submit it as you would any generated mask. The run accepts and submits nothing.

A case gets no mask, and is listed with the reason, when the hosted model finds the label on none of the slices or gives no usable box, when its boxes on neighbouring slices do not overlap at all, when the local model draws nothing, or when a slice that was to be outlined has no valid outline. Nothing is guessed, so the case stays for a person to annotate in a viewer. A slice whose answer was refused, cut off or malformed, or that the service did not answer, is never read as a slice without the label. The run stops when three requests in a row go unanswered, or when the service refuses the request or the credential. It then appears as failed in **Activity** with the number of cases that have a mask, and those masks stay in **My Work**. Cancelling keeps the finished masks and nothing of the case in progress. **Activity** shows how many images each run sent to which model.

The mask is a first draft for a person. The hosted model can take another region for the label, and the local model can spill into what lies next to a large label or stop short of its ends, so look at the first and last slices of the label and at its borders.

## Check generated masks with a vision model

In **My Work → Generated masks**, select masks and choose **Check with a vision model**. **Agents → Mask check → Check generated masks** does the same for every generated mask that waits unchanged. A [hosted vision model](providers.md#bring-your-own-vision-model) looks at slices of each selected mask and answers, for each label on each slice, that the outline looks right or needs correction, with named issues and a short note. It gives no number for how sure it is. Annotators and managers can run a check on the masks they could send to pending review. A reviewer cannot. Without a hosted vision model in the project the page says so; a manager adds one under **Models → Add model → Use a hosted vision model**. The workspace assistant does not start a check.

The dialog states what would leave the server before anything is sent: the number of cases, slices and images, the model, the host that receives them and the label names. **A few per label** sends the slice where the label is largest and the slices a quarter and three quarters of the way through it. Slices that the shape checks flagged take the places of those two. **Every annotated slice** sends each slice that has the label. A 2D image is one picture for each label. Each slice is one request with one image cropped around the label: the plain slice beside the same slice with the label's outline and a light tint. Tick the approval to send images to the model. The check is refused when the masks, the cases, the model or the project changed after the preview, and one check sends at most 1,000 images.

The check runs in the background, appears in **Activity** as **Mask check** and can be cancelled there. Its advice is listed under each mask, followed by a sentence that names the model and says that it did not change or approve the mask. Each line names the label and the zero-based source K slice, so you can open the case in a viewer and look at that slice. A slice whose answer was refused, cut off or malformed, or that the model's service did not answer, is listed as **Not judged, look at it** and is never read as approval. One unanswered slice does not stop the check. The check stops when three slices in a row go unanswered, or when the service refuses the request or the credential, and then says how many slices were answered. A cancelled or stopped check keeps the answers it received.

For a volume the advice also lists, under **Look at these yourself**, the first two and the last two slices of each label, whether or not they were sent. The ends of a label are where a generated mask is most often wrong and where a vision model's check is weakest.

The advice is kept with the check in **Activity**. It never selects, accepts, rejects or submits a mask, and reviews, exports, training and evaluation do not read it. A check changes a mask only when you ask it to [correct what it flags](#correct-what-the-check-flags). A vision model can be wrong in both directions, so use the advice to decide where to look first. Masks with saved viewer edits, whole slides and video are not checked: the check reads the generated mask as the model produced it.

### Correct what the check flags

The dialog offers **Correct what it flags, with** a local model when the project has one that draws a label from a box on a single slice: SAM 2.1, MedSAM2 or nnInteractive for volumes, and SAM 2.1 for 2D images. The option is off until you tick it, and a check without it changes nothing. A model that was fine-tuned more than once is listed once, with its versions in a second menu, newest first. Without such a model the dialog says which model is needed.

With the option ticked, every slice of a case is checked first. Each slice that the vision model flagged is then tried once:

- Where the vision model sees no part of the label on the slice, the label is taken off that slice.
- Where it drew a corrected outline, the local model draws the label again. It is prompted with the box around that outline on that slice, and SAM 2.1 and MedSAM2 read the slice at the contrast the vision model was shown. The outline itself is never filled in.
- The changed slice is sent to the same vision model once more, shown the same way. The change is kept only if this second check passes it. A slice that is flagged again, not judged or not answered stays as it was generated and stays flagged, with the reason.

Slices that passed and slices that were not judged are never changed. Neither are the ends of a label, which a check that corrects works out twice:

- The first two and last two slices of the label in the generated mask are never changed.
- A generated mask can run past its label. Once every slice was checked, the slices on which the vision model sees no part of the label are left out, and the first two and last two annotated slices that remain are not drawn again. A flagged slice among them stays as generated and stays flagged, with the reason. A slice that was left out can still have the label taken off, unless it is one of the first two or last two slices of the generated mask.

A flagged slice also stays as generated when the vision model drew no outline, when the local model draws nothing in the box and when the new drawing would overlap another label.

When at least one slice of a case changed, the case gets a new generated mask. It stands in **My Work → Generated masks** where the checked mask stood, and the checked mask is no longer offered. The advice under it names both models and says how many slices the local model drew again, from how many the label was taken off, how many flagged slices stay as generated, and that nobody has approved the mask. Open it in a viewer, edit it, check it again or send it to pending review as you would any generated mask. Your edits to it are timed as usual. How much you changed is not counted against either model, because both produced its pixels.

The preview states the largest number of images that can leave the server, because every flagged slice that could be corrected can be sent a second time, and it names the local model. Your approval covers that plan: the check is refused when the local model changed after the preview, and it never sends more images than the preview stated.

A mask with saved viewer edits is refused before anything is sent. A mask that was edited, submitted or replaced while the check ran keeps its advice and gets no corrected mask. A check that is cancelled or stops in the middle of a case keeps nothing of that case's corrections. Nothing accepted, submitted or reviewed is ever changed.

The corrected mask is a proposal for a person, and its limits follow from how it is made:

- The first and last slices of a label are never corrected automatically. They stay listed under **Look at these yourself**, together with the first and last slices that remain once the slices without the label are left out. Those depend on the vision model's answers: where it sees the label on a slice beyond the label's true end, the label's true first or last slice can still be drawn again.
- The local model's drawing can be worse than the generated slice. This happens on slices that were nearly right and where only a small tip of the label is visible. The second check decides whether a change is kept and does not catch every such slice, which is why a person still reviews the mask.
- The second check is made by the same vision model that flagged the slice and placed the box. A model whose outlines land beside the label gives the local model a poor box, so inspect corrected slices as carefully as flagged ones.

## Learn from accepted references

**Learning advisor** reports training and validation groups, new or revised training cases and the latest available evaluation for a trained version. Inspect the Dice change of each label and case regressions before you use a new version. Training and comparison each use their own controls. [Training and evaluation](workflows.md#train-a-model) preserve the model-specific split and base weights.

## Take a label from first annotations to a local model

**Overview → Project agents → New label** takes one label of a project from its first masks to a small model that runs on this server, and says how that model scored on held-out cases. It never chooses which model is used: a trained version is listed under **Models**, and people choose it wherever a model is chosen. Once a manager has started it for a label it [goes on by itself](#going-on-by-itself) and waits only for the people who review. It is listed under **Project agents** and on the [Agents page](#the-agents-page): a manager of a project that has at least one volume opens it from either, and everyone who works in the project reads there how it stands with each label it was started for. New label works on volumes: ordinary 2D images, whole slides and video are left out, and the dialog says so.

Choose a label in the dialog, or choose **Add a label…** at the end of the list to give the project one more by name. A project whose images were imported without labels has none yet, and the dialog opens on that choice. Adding a label is a manager's and starts nothing: the dialog then opens on the new label. A name the project already has is refused, a project holds 31 labels besides Background, and the ID of a removed label is never given again.

Choose **Cases per batch** and **Training model** on the main form. The Start preview lists the model, mode, batch size, held-out split, training threshold, review policy and image sharing. Expand **Training details** for the training configuration and review rules.

| Training model | When to choose it |
| --- | --- |
| U-Net (default) | Use the project’s standard settings or supply your own training configuration. |
| [nnU-Net v2](providers.md#nnu-net-v2) | Plan the network and preprocessing from the training cases. Choose **CT** or **MRI** for single-channel volumes. Use a single sequence for MRI. |

**Start New label** saves your choices and creates the training setup. Closing the dialog before starting discards edits to these settings. The training model and held-out share are fixed once the run starts.

The dialog shows how first annotations are made, the **Go on by itself** switch with who turned it on and when, and the steps as a short list: the current one marked, each finished one marked **done**, and the one whose work is running marked **under way**. At the right it shows what New label is doing with the label, or the preview of a step that is chosen. A preview states what the step would do and what would leave the server. Nothing happens for a label until a manager confirms **Start**. A step that can run now can always be chosen in the list and confirmed by hand, and a step that sends images needs your approval of the model and endpoint. While the dialog is open it reads where the label stands every few seconds, so a step that New label takes meanwhile shows; settings that are open and not saved stay as you left them. **Record** and **Advanced** are closed until you open them. Opened again, the dialog shows the label it showed last for the project in this browser session; a label named in chat or just added is shown instead.

New label stores the label's settings and the steps it took by itself. Where the label stands is worked out from the project's masks, review decisions and model versions each time it is asked for. Work done elsewhere in the workspace therefore counts: a mask submitted from a viewer, a decision recorded in **Reviews**, a training run started under **Models**. A confirmation is refused when the project, the label's settings, its training setup, its versions or the chosen cases changed after the preview, and the dialog asks you to review the plan and confirm again. It then reads where the label stands and previews the same step again by itself, so the plan you see is the current one and the same button confirms it. The refusal stays in view until you confirm or choose something else.

The workspace assistant can open the dialog with `Open New label for spleen.` Its reply states the label's route, its next step and what that step would do, and whether the label goes on by itself: under whose confirmation for a started label, or that it will after Start. The reply starts nothing and approves nothing. For a name that is no label of the project, the reply says so and the dialog opens on **Add a label…** with that name filled in.

### The two routes

- **A local specialist model supports the label.** VISTA3D or a TotalSegmentator model of the project lists a class with the label's name. That model makes the first annotations on this server and nothing leaves it. The label's own trained version is later compared with the specialist on the held-out cases whose accepted masks did not begin as the specialist's own. Below this is called the specialist's route.
- **No local specialist model supports the label.** A hosted vision model finds the label on a few slices of each case, and MedSAM2 or nnInteractive draws the mask on this server, as in [the first masks of a label](#make-the-first-masks-of-a-label-with-a-hosted-vision-model). This sends images to the hosted model's host. The route sentence names that model and host, and says so when the project has no hosted vision model. When the label's name is close to names a specialist supports, the dialog lists up to three of them. Below this is called the route of a new label.

**Treat as a new label** skips a local specialist for first annotations and comparisons. A hosted vision model can help make the first annotations, and the trained version is scored on its own. Before Start, the switch appears when a specialist supports the label or the switch is already on. Changes take effect when you start. During a run, changes take effect immediately.

### Going on by itself

Confirming **Start** is the one confirmation a label needs. From then on New label takes each next step itself, under the confirmation of the manager who started it, and waits only where people are the next step:

1. It makes the first annotations in [batches](#change-the-batch-size) of up to 5 cases by default.
2. It waits while generated masks and submitted cases of the label wait for a person. More masks are not made meanwhile.
3. When enough patient groups are accepted it trains and compares the version on held-out cases, and says how the version scored.
4. It makes the first annotations of the next cases, with the same model as before, and so on round by round until no case is left without a mask.

New label leaves the project's model defaults unchanged. A local specialist makes the first masks when it supports the label. On the route of a new label, the chosen hosted vision model locates the label and a local model draws the mask. To have a trained version annotate the remaining cases, choose it in [**Generate masks**](#inspect-and-correct). New label counts the masks of its label whoever made them, so those cases go on to review, training and the next comparison like the others. A held-out case is what scores the version, and a mask that began as the model's own would agree with it. **Generate masks** with a trained version therefore leaves out the cases that are held out for its training setup and lists them as “Excluded · Held out (3)”. One model run on one case, as a viewer starts it, is not held back. Where such a mask of a held-out case is accepted all the same, [the comparison does not score it](#the-steps).

Each step is planned and run exactly as that manager's own confirmation would run it: the same plan, the same refusals, and the same check that nothing changed between the plan and the run. New label looks at a label every few seconds when the project has changed, takes one step at a time for it, and takes none while work of the label is queued or running. It acts only while the account it goes on under still manages the project; after that the label waits until a manager turns **Go on by itself** on again. The loop runs in the server that `monailabel start` launches.

**Choose a vision model.** Under **Advanced → Hosted vision**, select a **Vision model** for this label. Check **Provider** and **Endpoint**, then choose **Start New label** for a new run or **Save settings** for an existing run. The initial selection is the project's default annotation model when it is a configured hosted vision model, otherwise the first configured vision model. The selection applies to hosted first annotations and mask checks. If a saved model is unavailable, reconnect it or choose another. Local specialist annotation stays on this server.

**Automatic image sharing** starts off. A manager can confirm a single step in its preview. To allow later steps, use the optional second checkbox in that preview or select **Allow automatic image sharing** under **Advanced**, confirm the model and destination, then choose **Start New label** for a new run or **Save settings** for an existing run. This may send image slices, mask outlines, label names and guide notes. Charges may apply. Without approval the agent skips automatic mask checks and waits for a manager before hosted first annotations.

Approval applies only to this label, model and endpoint. Two models using the same gateway need separate approvals. Changing the selection clears the previous approval. Older approvals that named only a host need confirmation again. To revoke approval during a run, clear the checkbox and choose **Save settings**.

**It stops instead of trying again.** A job that New label started and that failed or was cancelled stops the label at that step, with the error in the sentence; so does a step that ran and left the label where it was. A job that a restart of the server interrupted is started once more, and stops the label the second time. A step that cannot run yet, such as a comparison with too few accepted held-out groups, waits and is planned again when the project changes. A manager's own confirmation of the step in the dialog clears a stop.

**The switch.** **Start New label** saves your **Go on by itself** choice. During a run, changing the switch takes effect immediately. Off, a manager confirms each step as its preview is shown, and the dialog chooses the proposed step for you. Turned on for a started label, the label goes on under the manager who turns it on, from that moment. A label that was started before New label went on by itself is off until a manager turns it on. Before Start the switch decides what happens after Start.

How a label stands is one of these states, with one sentence:

| State | Meaning |
| --- | --- |
| Working | A step's work is queued or running, shown with its progress, or New label is about to take a step |
| Waiting for review | Generated masks wait in **My Work** or submitted cases in **Reviews**. The sentence counts them, and a second one says what the review leads to |
| Waiting for people | Every case without a mask is held by other work, such as a draft that someone has open in a viewer. The sentence says how many cases and why, and New label goes on when one of them is free again. Nothing here is a manager's to do |
| Waiting for a manager | A step needs a manager: an approval to send images, or something the sentence names, such as a model to add |
| Stopped | When a manager stops a run, choose **Resume run**. If a step failed, was cancelled or changed nothing, a manager confirms the step in the dialog to go on |
| Done | Every case is accepted and no further step is due. The sentence says how its latest version stands: its score on held-out cases, and whether that meets what the run asks of a local model |
| A manager confirms each step | **Go on by itself** is off |

**Where to follow it.** Each started label is [one run](#one-run-of-new-label) on the [Agents page](#the-agents-page), for everyone who works in the project: its state, its round, the progress of the work under way, who it waits for and how its latest version stands. Its banner leads to what waits for you: a button such as **Inspect 3 masks** opens My Work for the masks you can inspect and submit, and one such as **Review 2 cases** opens Reviews for managers and reviewers. A manager also turns **Go on by itself** off and on there and opens the dialog. **Overview → Project agents** shows the same run as a row while it is not finished, and **My Work** names the label over the generated masks and pending reviews that come from it. All three follow the project as it changes. `GET /api/projects/{project_id}/label-agents` returns the same for a project member.

When a version is trained, the label's run says that it is trained and listed under **Models**, with its score and whether it meets what the run asks of a local model or which part is missing. A version can be chosen by name wherever a model is chosen, such as **Generate masks** and the viewers' model lists. New label makes no version a default: what is used when no model is chosen stays as the people of the project set it under **Models**.

### The steps

New label takes one step at a time, in this order of preference: compare, train, check. When none of these is its turn it waits for the masks that wait for people, and after that makes first annotations of the next cases, with the model that made the first ones. With **Go on by itself** off it proposes the step in the same order and a manager confirms it. Work of the label that is queued or running is named under the steps and is not started a second time.

A step is marked **done** when it is finished as the label stands, and the mark goes when something of it is open again: Start once it is confirmed; First annotations when no case is left without a mask of the label; the check when a check has looked at masks of the label and none waits for one; the review when a case is accepted and no mask waits for a person; training when a version exists and training is not proposed again; the comparison when the latest version has one on enough held-out patient groups. The comparison is the last step of a round.

| Step | What it does | What leaves the server |
| --- | --- | --- |
| Start | Creates the label's training setup, named after the label, and gives every patient group its place: training or held out. Evaluation-only cases stay outside. The places are chosen before any case is annotated | Nothing |
| First annotations | Generates masks of the label for cases that have none, up to the [saved batch size](#change-the-batch-size) unless you give a number. Held-out cases come first while the comparison still needs them | Nothing on the specialist's route. Otherwise up to the stated number of images, each one slice |
| Check with a vision model | A hosted vision model looks at the label's generated masks that no finished check has looked at, and a local model can correct what it flags | Up to the stated number of images, each one cropped slice |
| Review by people | Nothing to confirm, and the one step New label never takes. People inspect, edit and submit the generated masks in **My Work**, and reviewers decide in **Reviews**. The dialog and the label's run on the Agents page open either page | Nothing |
| Train a local model | Trains the label's training setup on the accepted training groups | Nothing is sent to a hosted model. Training runs on this server or on a training worker registered with it |
| Compare on held-out cases | Scores the latest trained version on accepted held-out cases | Nothing |

**Start.** The held-out share is 20 percent of the patient groups, and at least one group when the project has more than one. A patient group imported later gets its place when first annotations are next confirmed: the dialog says how many cases wait for a place, and that preview says how many groups it places and how many of them are held out. Held-out cases are never trained on, and a person always reviews them.

**First annotations.** On the route of a new label the preview repeats what [Generate masks](#make-the-first-masks-of-a-label-with-a-hosted-vision-model) would state for the same cases: the largest number of images that can leave, the hosted model and its host, and the local model that draws the masks with the terms of its weights. Held-out cases get a first annotation too and then wait for a person. Evaluation-only cases are never sent. A case whose label is not found gets no mask and stays for a person. Without a hosted vision model, or without MedSAM2 or nnInteractive in the project, the step says which one to add under **Models**.

A case holds one mask, which can cover several labels. Generating a mask of this label for a case that already has one would put the new mask in its place, so the step takes a case only while nothing of it is submitted and no other work on it is under way. A case that is submitted without this label, or that has a generated mask of another label, a draft or an assignment, is therefore closed to it, although it has no mask of this label. In a project with more than one label the step counts the cases it can take now, for example '5 of the 10 cases without a mask of "Liver" can get a first annotation now.', and its preview counts the others by reason and says why they are closed: "Left out: 3 submitted without this label, 2 with a generated mask of another label. A case holds one mask, so one is generated only where nothing is submitted or under way." When no case can be taken the step is not offered, and a note says how many cases are closed and why. Such a case gets the label when a person adds it to the case's mask and submits it again.

**Check with a vision model.** This is the [check of generated masks](#check-generated-masks-with-a-vision-model), planned for this label with one preview and one approval. It is proposed on the specialist's route, so that a hosted model looks at the specialist's masks before a person does. On the route of a new label it can be chosen and is not proposed. New label takes it by itself only under the standing approval to send images, on the specialist's route or with auto-accept on; without that approval it is left out and a note says so. It sends a few slices per label, and a local model corrects what it flags when the project has one that draws a label from a box on a slice; both are settings. Masks with saved edits are left out. One check takes at most 100 masks and 1,000 images, and the preview says how many masks wait for the next one. Afterwards the step sentence counts the masks a check looked at and the slices it flagged, corrected, left for a person and did not judge. The check is optional. On the specialist's route without a hosted vision model it is left out and the label goes on to the review by people; a note then says that the check was left out, that it is optional, and that a manager adds a model for it under **Models → Add model → Use a hosted vision model**.

**Review by people.** While people are the next step, the dialog offers **Open My Work**, where the label's generated masks wait under **Generated masks**, and **Open Reviews** when submitted cases wait for a decision. Either closes the dialog and opens that page. A comparison needs held-out cases accepted, so a note names the held-out cases that wait and where they wait, the first eight by name.

**Train a local model.** Training starts at 10 accepted patient groups, and a manager can confirm it earlier once at least one training group and one held-out group are accepted. It starts again when the accepted training groups have grown by 50 percent over what the latest version was trained on. With **Go on by itself** off it is proposed at the same points. A U-Net trained on few cases can scatter small pieces of a label over a volume, so New label creates its U-Net training setup with [`pieces` set to `as-trained`](workflows.md#train-a-model): each version keeps at most as many separate pieces of the label as its training masks have, the largest ones, and the Start preview says so. The recipe's own run settings are a quick trial, so the setup also gets longer ones: 50 epochs of 100 steps with batches of 2. When the project's volumes are longer than 256 voxels on their longest side, it also gets a `spacing` that resamples them to about 256 voxels on that side, and crops of 96 voxels, so that one crop covers a useful part of the body. On CT, training keeps the range of intensities that the label has in the accepted masks, and the training log states it; [Train a model](workflows.md#train-a-model) describes this and how a version predicts. The Start preview under **Training details** and the Train preview show the run settings, and Models → Training → Start training changes them for a run. Anything saved in `recipe_settings` takes the place of these defaults, and a setup that already exists keeps its own settings. For a label that can have any number of parts, such as lesions, save `"recipe_settings": {"pieces": "all"}` with `PUT /api/projects/{project_id}/labels/{label_id}/agent/settings` before Start. nnU-Net has no such setting.

**Compare on held-out cases.** The comparison needs 5 accepted held-out patient groups. On the specialist's route the trained version and the specialist are scored on the same held-out accepted cases. The specialist's score counts only where it is a measurement. An accepted mask that began as the specialist's own mask stays closer to the specialist than to any other model, however a person changed it, so the specialist's Dice on that case is agreement with itself: 1.000 where the mask was accepted as it was. New label reads the specialist's score on the other held-out cases. Where no accepted mask began as the specialist's, that is its pooled Dice on all of them. Where some did, it is the mean of each case's Dice on the cases whose masks did not, beside the version's on the same cases, once those cases make up the patient groups that a comparison needs. With fewer, the specialist has no score of its own and the version is judged without it, as on the route of a new label. The preview of the comparison says which of these holds before anything is scored. A mask began as the specialist's own when its generated mask was sent to review, as it was or after a person changed it in a viewer, when a reviewer corrected it while accepting it or a person changed it later in a viewer, when it was restored, and when a local model drew flagged slices of it again. A mask that is imported in its place begins anew. On the route of a new label the trained version is scored on them alone, and the comparison also measures how close the stored first annotations of those cases were to what was accepted. A version is never scored on a case that it, or a version it grew from, trained on. Nor is it scored on a held-out case whose accepted mask began as a mask of the label's own training setup, of this version or of another: its Dice there is agreement with itself, as the specialist's is on its own masks, and the same reading of where a mask began applies. The comparison leaves such a case out when it chooses its cases, so the stored score never contains it, and its preview says so before anything is scored: “The accepted masks of 3 other held-out cases began as Spleen local model's own, so they are not scored.” The held-out patient groups that a comparison needs count only the groups it can score. With too few of them the step says, for example, “A comparison needs 5 accepted held-out patient groups whose masks were not begun by the model, and there are 2.” A comparison that was stored before this was done, and that scored such cases, is read on its other cases: the version's Dice is then the mean of each of those cases' own Dice, and its patient groups and lowest case are theirs. One that scored no other case is no score: New label says so, does not list it, and proposes **Compare on held-out cases** again once enough groups can be scored. Each Dice is one figure for the held-out cases taken together, with their voxels pooled, and not the mean of the cases' own scores: a large case weighs more than a small one, and one case that came out wrong can hide behind the others. So a comparison also keeps each held-out case's own Dice, and the record names the case that scored lowest. What the run asks of a local model reads both: the pooled figure and the lowest case.

A split that holds out fewer patient groups than a comparison needs can never reach one, however many cases are accepted. The Start preview says so in a note, and from then on New label says it where the label stands, for example "Only 3 patient groups are held out and a comparison needs 5. Import more cases, or lower the number under Advanced.": in the sentence of the Train and Compare steps and when nothing waits, and as a note while another step is where the label stands.

**What the run asks of a local model.** A compared version meets what the run asks when four things hold: enough accepted held-out patient groups, a Dice of at least 0.85 on them, on the specialist's route a Dice not below the specialist's on the held-out cases whose accepted masks did not begin as the specialist's own, and a Dice of at least 0.70 for every held-out case on its own. It is a statement of where the version stands and decides nothing: no model is chosen, changed or replaced by it. A version that meets it is named with its score and with what was asked, for example "Liver local model scored 0.931 on 6 held-out patient groups, which meets what this run asks of a local model (0.850, every case 0.700). Choose it wherever a model is chosen." On the specialist's route what was asked names the specialist where it has a score of its own, as in "(0.850, every case 0.700, not below VISTA3D)". Where the accepted masks of the held-out cases began as the specialist's own, as they do when its first annotations were accepted, the sentence says why the specialist has no score: "Spleen local model scored 0.949 on 9 held-out patient groups, which meets what this run asks of a local model (0.850, every case 0.700). Their accepted masks began as VISTA3D's own, so VISTA3D has no score of its own on them. Choose Spleen local model wherever a model is chosen."

Otherwise the sentence says which part is missing and that the label trains again when more cases are accepted, for example "Spleen local model scored 0.714 on held-out cases, below 0.850. It trains again when more cases are accepted." or "Liver local model scored 0.867 on held-out cases, but scan-07 scored 0.533 on its own, below 0.700. It trains again when more cases are accepted." On the specialist's route the sentence carries the specialist's score on the same cases, for example "Spleen local model scored 0.875 on held-out cases, below VISTA3D, which scored 0.920 on the same cases. It trains again when more cases are accepted." Where only some accepted masks began as the specialist's own, it names the cases that the two were compared on: "Spleen local model scored 0.714 on the 2 held-out cases whose accepted masks did not begin as VISTA3D's own, below VISTA3D, which scored 0.857 on them. It trains again when more cases are accepted." New label says this wherever the label stands once the version has been compared: in the sentence when nothing waits, and as a note while another step is where the label stands. That includes a version that met what was asked until a number under **Advanced** was raised above its score. Where accepted held-out cases are left out because their masks began as the model's own, the sentence says how many after the score: “Spleen local model scored 0.931 on 6 held-out patient groups, which meets what this run asks of a local model (0.850, every case 0.700). The accepted masks of 3 other held-out cases began as Spleen local model's own, so they are not scored. Choose Spleen local model wherever a model is chosen.” Where the score rests on too few groups for that reason it ends with “A comparison needs 5 held-out patient groups whose masks were not begun by the model.”

The floor for each case applies on both routes, on the specialist's route to the trained version's own Dice on each case. A held-out case in which neither the accepted mask nor the version's mask has the label has no Dice of its own and is not counted. A comparison that kept no score for each case, as one made before those scores were kept, does not meet it: New label says so, and **Compare on held-out cases** is proposed again. A floor of 0 under **Advanced** leaves this part out.

Which model is used is chosen by people where they annotate: in a viewer, in a dialog that runs a model, or by naming it in a prompt. New label chooses none and offers no step that does. A run of an earlier release could make a version the label's default: that stays in the label's record and in the run's activity as what happened. Such a default stays as it is; deleting the model leaves the label without it.

**Models** shows the label's training setup as one card, with its versions in the window that the card opens, and marks no model as a default. A comparison on the specialist's route is an evaluation and is listed under **Models → Evaluation** like any other. A comparison on the route of a new label has no baseline; it is listed there, and under the version in the model's window, as **New label comparison** with the label, the Dice, the held-out cases and the day, and the label's **Record** has every comparison with what the run asked of a local model.

When nothing waits for the label, New label says where its latest version stands before it says so: its score, and that it meets what the run asks of a local model or which part is missing. While no step is chosen, as when people review or nothing waits, the dialog says where the label stands once, in the panel at the right; with a step chosen that panel shows what the step would do and the sentence stays under the steps.

### Settings

Before Start, the preview reflects edits in **Advanced**. **Start New label** saves them when it creates the run. Automatic image sharing and auto-accept still require explicit confirmation. On an existing run, choose **Advanced → Save settings** to apply changes. If another manager has updated the settings, the dialog loads their changes and tells you that your edits were not saved.

| Setting | Default |
| --- | --- |
| Go on by itself, the switch above the steps | On |
| Cases per batch for first annotations | 5 (1–100) |
| Train at accepted patient groups | 10 |
| Train again after growth of (%) | 50 |
| Held-out share (%) | 20 |
| Minimum accepted held-out groups for evaluation | 5 |
| Dice asked of a local model | 0.85 |
| Dice every held-out case needs | 0.70. 0 leaves it out of what is asked |
| Training model | U-Net. nnU-Net v2 requires CT or MRI. |
| Slices a check sends | A few per label |
| Automatically fix flagged mask errors | On. Corrections require a compatible local model. |
| Auto-accept | Off |
| Automatic image sharing | Off. A manager confirms the vision model and endpoint for this label |

The recipe and the held-out share are fixed once the label is started, because the training setup and its split exist. Delete the training setup under **Models** to choose again.

### Auto-accept

Auto-accept requires a vision check of every annotated slice. While it is on, **Slices a check sends** shows **Every annotated slice**. Turning auto-accept off restores the previous slice preference. If automatic image sharing is off, a manager can open **Preview check** from a waiting run to review the destination, image count and approval for one check. Opening the preview sends no images.

By default New label accepts nothing: every generated mask waits for a person. A manager can turn on **Auto-accept** under **Advanced**, which needs a second tick that confirms that cases may be accepted without a person. The dialog then names the manager who turned it on and the day, in UTC.

Auto-accept acts in one place only: a check of New label while the setting is on, whether a manager confirmed it or New label took it by itself under the standing approval to send images. The preview of that check says who turned the setting on and when, that training cases whose every checked slice passes, the label's first and last slices among them, are submitted and accepted without a person, that held-out and evaluation-only cases always wait for a person, and how many of the masks are of training cases. With the setting on the check sends every annotated slice, because the rule needs all of them. A check started from **Generated masks** never accepts anything.

A case is left for a person, with the reason in the check's log, when any of these holds:

- It is held out or evaluation-only, or it has no place in the split yet.
- A checked slice was flagged, was not judged or was not answered, or the check stopped before it had looked at every slice of the case.
- The first and last slices of the label did not all pass as they were generated. A corrected mask qualifies only when every slice passed after the second look and those ends passed without a correction.
- The mask has saved edits, holds other labels too, was flagged by a shape check, or changed during the check, or a reviewer is assigned to the case.
- The setting was turned off or the label's settings changed during the check, or the check was cancelled.

Turning auto-accept on is refused in a project that requires a different reviewer, because an automatic decision has no reviewer. It also stops accepting when the account that turned it on no longer manages the project, until a manager turns it on again.

An automatic decision is shown as made by New label, never by an account. Its comment in **Reviews** names the manager's setting, the day it was turned on, the hosted model and the number of slices it passed, and exports carry the same decision. A separate record keeps the manager, the time the setting was turned on, the settings version, the check, the model and the slices. The label's record lists the case as accepted by New label under that manager's setting, with its correction time as not measured. A manager undoes the decision in **Reviews** like any other, by recording **Pending review** or **Needs changes**.

Auto-accept trades review time for risk. A vision model's check is a filter and can pass a wrong slice, most often at the first and last slices of a label. In a measurement on real errors of a specialist model at the ends of a label, the best hosted model passed 3 of 12 wrong slices. Held-out cases are kept out of it so that the score of a trained version always rests on masks a person reviewed.

### The record

**Record** shows what the label cost and what it produced:

- The images sent to hosted models for this label, by purpose, model and host. Each image is counted before it leaves the server, and the count stays when samples and jobs are deleted.
- Each accepted case, including any marked **evaluation only**, with the day it was accepted, the correction time and the number of edits the viewer measured, and whether it is held out. For a mask that a person drew from nothing, the time is the time at work on it. A case that a viewer did not time, or that auto-accept accepted, says "not measured". `GET /api/projects/{project_id}/labels/{label_id}/agent/record` also gives, for each case, the models that made its first mask (on the route of a new label the hosted model that found the label beside the local model that drew it) and the share of that mask that the accepted one changed. The share is measured also for a mask that a check corrected, which two models made; such a correction is counted against neither model in **Correction analytics**.
- Each trained version with the number of patient groups it was trained on and its held-out scores: the one from training, and each comparison with the specialist's score or the closeness of the first annotations, the Dice that was needed and the held-out case that scored lowest on its own. Where held-out masks began as the specialist's own, the record says that the specialist was not scored, or gives its score and the version's on the other cases. A comparison that was stored with cases whose masks began as the label's own model's is listed by its other cases, with how many it leaves out. On the route of a new label the comparison also keeps the Dice that every case needed, shown beside the lowest case. When a label has more than one version they are numbered in the order they were trained, as on the Models page ("Liver local model · v2").
- For a version that a run of an earlier release made the default, the day, the default it replaced, and whether the previous default was restored afterwards.
- The steps that New label took by itself, each with the time and the manager under whose confirmation the label went on. A step that a manager confirmed by hand is not listed here.
- The steps that New label holds as the label stands, each with the reason.

The label's [run on the Agents page](#one-run-of-new-label) shows the same record by part: the versions and their scores under **Model**, and the steps, the images sent and the accepted cases under **Activity**.

## Check a dataset release

Choose **Check release** to preview a reviewed dataset. The report counts groups, accepted references, recorded annotation sources and coverage by label. Coverage includes confirmed absences. Missing or unreviewed submissions, unresolved uncertainty, duplicate sources and independent evaluation groups are excluded. For region and video work, every declared unit must have a current accepted reference. The archive contains the original source and the reviewed regions or frame ranges, with no unreviewed aggregate mask.

**Prepare reviewed ZIP** rechecks the release fingerprint when capturing the dataset. If a reference or decision changed, reopen the report. Download the ZIP from the dialog or **Activity**. Read `dataset-card.md` for scope and limitations. Use `manifest.json` to match files, classes, revisions, decisions, geometry and checksums. The fingerprint identifies the release inputs. Each archived file listed in the manifest has a separate SHA-256 checksum.

As in the [Open-H Embodiment contribution workflow](https://github.com/open-h/open-h-embodiment), local checks and a dataset description help a recipient understand the material. MONAI Label uses its own image, mask and video formats. Original source files and metadata can contain identifiers. Verify approvals, consent, de-identification, licensing and intended use before sharing. Exporting creates a local archive without publishing it.

## Verify a download offline

Open **Verify download offline** in a completed export to see the command with the archive name and expected SHA-256. Run it from the download directory. The following example uses a local ZIP and checks each file against the included manifest.

```bash
monailabel-client verify-export dataset.zip
```

Use the command from the export dialog with `--sha256` to check the whole archive, including the manifest, against the server's recorded digest. The verifier reads the archive without extracting files, signing in or sending data to a service. It checks membership, file sizes and checksums, declared dimensions and affine validity, region and frame bounds, decision links, and reviewed release counts. A failure returns a nonzero exit code and a JSON report with issue codes. A valid result only covers these checks. Inspect pixels, labels and privacy separately.

This follows the separation of automated checks and human review in [Open-H 4DPhysio's validation code](https://github.com/open-h/open-h-4dphysio/tree/main/src/open_h_4d_physio) and [Open-H RF's submission guide](https://github.com/open-h/Open-H-RF/blob/main/skills/open-h-rf-submission-eval/SKILL.md).
