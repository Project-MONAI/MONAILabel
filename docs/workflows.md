# Models and learning

[Models](assets/models.png) · [A model's window](assets/model-window.png)

Every project starts with the [standard model presets](providers.md) and keeps its own model choices.

## Create and manage models

**Models → Add model** connects a hosted/deployed endpoint or creates a trainable model. Use its name in chat. You choose the model where you annotate: in the viewer, in a dialog that runs a model, or by naming it in a prompt. **Models** marks no model as a default, and training does not change which model is used.

Search **Models → Annotation** by name, provider or a listed label. **Local only** and **Remote only** filter where inference runs. A **Remote inference** badge means using that model sends image data to its endpoint. Check **Details** for the provider and destination. Filtering leaves your model choices unchanged.

Each model is one card under **Models → Annotation**: its name, what kind of model it is, where it runs and what it annotates. A model that was trained in the project is one card however often it was trained. Its card says how many versions it has, which is the newest and that version's held-out Dice where it has one. For a manager, what can be done with the model stays on the card and is repeated in its window: **Manage model** opens its setup under **Training**, **Create project model** copies a pretrained model to fine-tune, **Change provider** chooses the connection of a hosted one, and a model that was added has **Rename** and **Delete**.

Click a card, or choose **Details** on it, to open [the model's window](assets/model-window.png). **About** has its provider, weights, model ID, documentation and license terms, and for a hosted model its **Inference URL**. **Labels** has what it annotates; a long list scrolls inside the window and has a field that finds a label by a part of its name, or by its class ID where the model numbers its classes. A model that takes boxes and points, or labels that a prompt names, says so there.

For a trained model, **Versions** lists every version, newest first: the day it was trained, the number of patient groups it was trained on, its held-out Dice as a bar from 0 to 1 beside the figure, and the lowest Dice that one held-out case has on its own. Choose a version to see below the list its comparison with the baseline, label by label, how it began and **Use as evaluation baseline**. The window opens on the version you chose the next time, and the card keeps naming the newest. A version that was never compared says so, and a Dice on masks that began as the model's own is [not shown as a score](#compare-and-manage-evaluation-sets). A comparison that New label made before the lowest case was recorded shows none. A model without versions has **Held-out comparison** in their place.

The window follows the project while it is open: a version that finishes training appears in the list, and the version you chose, the text in the field and the place of the list stay as they were. **Done**, the close button, Escape or a click beside the window closes it, and the keyboard is back on the card's **Details**.

- VISTA3D: CT annotation and fine-tuning.
- TotalSegmentator CT / MRI: separate 3 mm models, annotation, fine-tuning and continuation.
- U-Net: 2D/3D scratch training, fine-tuning and continuation.
- nnU-Net v2: automatically planned CT / single-sequence MRI training for custom targets; see [setup](providers.md#nnu-net-v2).
- SAM 2.1 / MedSAM2: local inference with spatial prompts; [prompted fine-tuning](providers.md#sam-21-and-medsam2-fine-tuning) and continuation. Create the setup with **Add model → Train a project model** or in chat.
- Hosted vision: image/slice annotation, localization and classification through supported adapters.

Use **Training → Rename / Delete** for trainable models, which renames or deletes the model with all its versions, and **Annotation** for annotation-only connections. Base models cannot be deleted. Active jobs must finish first, and a model that another training setup starts from is deleted after that setup. A model that is the project's default, or a label's, is deleted like any other: the project is left without that default, and a request that names no model is asked to choose one. Completed run records are retained.

Store keys in **Models → API keys** or server environment variables. See [model connections](providers.md).

## Train a model

In **Models → Training → Start training**, choose labels and an evaluation option:

| Option | Behavior |
| --- | --- |
| Without evaluation | Train accepted samples, including a single source; report no held-out score |
| Fixed | Use a named accepted reference set excluded from all training |
| Percentage-based | Maintain a stable, model-specific split over independent source groups |

To fine-tune or resume, choose **Model to start from**. A model with several versions is listed once, and **Version** chooses among them, newest first.

Patient, slide and procedure groups stay together. Percentage splits need at least two groups. Existing assignments remain fixed; previously trained cases cannot move into evaluation. Each run freezes image and annotation revisions.

**Filter samples** narrows training only; evaluation references stay fixed. Grouping can make a sample limit return fewer cases. **Training settings** overrides epochs, steps, batch/crop size, learning rate and other recipe settings for the run. Patch-sampled epochs need not visit every image. Neural models train and run on an NVIDIA GPU. On a machine with several, set `CUDA_VISIBLE_DEVICES` before starting the server or a worker to choose the one they use.

Choose **Check readiness** in the training form to preview the current run. Expand the case list to see training and held-out groups, sample counts and exclusions such as pending review, missing label coverage or reserved evaluation data. Edit the settings and check again to update the preview. The preview is read-only. It leaves splits, published references, snapshots and jobs unchanged. Starting training checks the current workspace again.

The U-Net recipe trains on random crops. Crops of a 2D image are mirrored at random along both axes. Crops of a volume are not mirrored, because a body has a head end and a front and its two sides differ: a mirrored liver sits where a spleen does. The learning rate falls from the run's **Learning rate** to zero over the run, along half a cosine, so the last steps settle the weights that the version keeps.

On CT the recipe finds the intensity range to train on. Volumes count as CT when each of them holds values as low as air, -500 or lower. Training then cuts every scan to the range that the model's labels have in the training masks, from the 0.5th percentile of the label with the lowest values to the 99.5th percentile of the label with the highest, before it scales each scan by its own mean and spread. The training log states the range, the version keeps it, and its predictions and regional entropy use it. A version continued or fine-tuned from another keeps that one's range, or goes without one as its parent did. Other volumes, 2D images and a setup with a fixed **Image intensity range** get no such range: each image is scaled by its own mean and spread, after the fixed range where one is set.

A version predicts in windows of its crop size that overlap by half. A version with a `spacing` puts the probability of each label back on the grid of the scan and decides the labels there, so an outline does not move in steps of the coarser grid. The range, the overlap and the way back are kept with each version. A version trained before they were predicts as it did: without a range, with windows that overlap by a quarter and with labels decided on the resampled grid.

A U-Net trained on few cases can scatter small pieces of a label over an image. A U-Net training setup whose setting `pieces` is `as-trained` counts, in each run, the separate pieces of every label in its training masks, leaving out specks under 1% of the label, and its versions keep of each label at most that many pieces, the largest ones; the rest goes back to the background. The pieces of a prediction are counted on the grid of the scan when the labels are decided there, and otherwise on the grid the model works on, so that a volume put back on a finer scan grid can show a few more. A continued version also counts what its parent counted. The default, `all`, keeps every piece, which a label that can have any number of parts needs, such as lesions. The setting is fixed for a version when it is trained: it is shown with the setup's settings as **Separate pieces kept**, and it is set when the setup is created through `POST /api/projects/{project_id}/learners`. [New label](agents.md#take-a-label-from-first-annotations-to-a-local-model) creates its U-Net setups with `as-trained`.

Accepted regions and polygon or pixel-mask frame ranges can train a 2D U-Net or fine-tune SAM 2.1. Unreviewed pixels are excluded from loss. Boxes alone cannot train segmentation. Polygons with changing vertex counts need explicit keyframes; conflicting class overlaps must be corrected. Accepted regions of a whole slide train and score 2D models as regions of an ordinary image do, read from the stored file, and every region of a slide stays on the same side of a model's training and evaluation split.

## Take one label to a local model

**New label**, under **Overview → Project agents** and on the [Agents page](agents.md#the-agents-page), runs this workflow for one label of a volume project: first annotations, an optional check by a hosted vision model, review by people, training and a comparison on held-out cases. It never changes which model is used: it says how the trained version scored, and people choose. A manager confirms its start. After that it takes each step by itself, waits only for the people who review, and sends images to a hosted model only under a manager's standing approval of the host; with **Go on by itself** off, a manager confirms each step. **My Work** and the overview show how far each started label is. It creates the label's training setup with a percentage-based split and gives every patient group its place before any case is annotated, so held-out cases are always reviewed by a person and never trained on. Training starts at 10 accepted patient groups. A trained version meets what the run asks of a local model with 5 accepted held-out patient groups, a Dice of at least 0.85 on them, a Dice of at least 0.70 for every one of those cases on its own and, where a local specialist model such as VISTA3D supports the label, a Dice not below the specialist's on the held-out cases whose accepted masks did not begin as the specialist's own. A held-out case whose accepted mask began as a mask of the label's own trained model is not scored, and its group does not count towards the 5: the model would be measured against itself. The numbers are settings of the label. The run goes on making first annotations with the model it started with until no case is left without a mask; to annotate the remaining cases with the trained version, choose it in **Generate masks**. The training setup, its versions and its runs are ordinary ones: they appear under **Models** and **Activity** like any other. See [Take a label from first annotations to a local model](agents.md#take-a-label-from-first-annotations-to-a-local-model).

## Training workers

Training can run on other machines. A training worker is a `monailabel worker` process that connects out to the server, takes one training run at a time, trains it with the same recipe code the server uses and returns the result. Local training stays the default: without a connected worker that can run the recipe, a run trains on the server exactly as it does without workers. Inference, interactive prompts and the evaluation after a run always stay on the server, so the server needs its own GPU.

Training on a worker sends that run's data to that machine. Read [what a worker can reach and what the server accepts from it](security.md#training-workers) before adding one.

To add a worker:

1. On the worker machine, install MONAI Label at the server's version: the same release, or a checkout of the same commit set up with `uv sync`. The worker needs no workspace folder. It needs an NVIDIA GPU.
2. In the workspace, an administrator opens **Team & roles → Training workers → Add worker** and names the worker. Its token is shown once, with the command to run.
3. On the worker machine, start the worker with the token in `MONAILABEL_WORKER_TOKEN`, or in a file named by `--token-file`:

```bash
read -rs MONAILABEL_WORKER_TOKEN && export MONAILABEL_WORKER_TOKEN
uv run monailabel worker --server https://label.example.org:8000
```

The first line waits for the pasted token and keeps it out of the shell history. For a server started with `--https`, copy `.tls/ca.crt` from the server's workspace folder to the worker and add `--ca-file ca.crt`. `--insecure-http` allows plain `http://` to another machine, which the worker otherwise [refuses](security.md#training-workers). `--recipe` limits the recipes the worker offers and `--spool-dir` chooses where a run's data is kept while it trains. `monailabel worker --help` lists every option. A recipe that fine-tunes a pretrained base downloads that base on the worker on first use, into `MONAILABEL_MODELS_DIR` or the user's cache folder.

**Team & roles → Training workers** lists each worker with its status, when it was last seen, the recipes, GPU and platform it reported, and the run it is training. Only administrators see the list. The log of a training job records where it ran: `Training on worker '<name>' (<GPU>).`, or a line saying that no connected worker could take the run and it trained on the server. With no worker registered, the log is unchanged. **Revoke** removes a worker.

A worker is offered a run when it has announced itself to the running server, was heard from in the last 30 seconds, offers the recipe and runs the server's MONAI Label version, and for nnU-Net the server's nnU-Net version. It reports progress every 5 seconds. The reply tells it when the job was cancelled; the job itself ends at once and does not wait for the worker. A run whose worker is silent for 60 seconds, or is revoked, returns to the queue, and after three lost workers the job fails with the reason. A queued run with no eligible worker left trains on the server. The queue is held in memory: restarting the server interrupts running jobs as before, and a worker announces itself again on its own. The worker keeps a run's data in a private folder under the system temp folder or `--spool-dir` and removes it when the run finishes, fails or is cancelled.

## Compare and manage evaluation sets

In **Models → Evaluation**, choose the model to evaluate and a model to compare against. A model with several versions is listed once, and **Version** below it chooses the version, the newest unless you choose another. The page checks the references and both training histories before enabling **Compare models**. It shows the sample count, labels and source. Both models are scored on the same accepted labels. When one of the two runs outside this server, such as a hosted vision model or a mask service, the page names it, and **Compare models** asks for your approval before the held-out images are sent to it. The assistant does not start such a comparison: it points to this page. A model's Dice on a case whose accepted mask began as a mask of that model is agreement with itself, however a person changed the mask afterwards: a model compared on its own accepted masks scores 1.000. So each side of a comparison is read on the other cases, and the stored evaluation stays as it was. For a trained model, a mask of any version of its training setup counts as its own. Where some cases remain, the **Held-out Dice** table of a model, under **Models → Evaluation** and in the model's window, gives the Dice of those cases and says how many they are: “0.940 on the 2 cases whose accepted masks did not begin as its own”. Where none remain it says “Not scored: the accepted masks of these cases began as its own”. A case that is left out for the model is no part of the comparison, so the baseline is read “on the cases that this model is scored on”. A Dice on some of the cases is the mean of each of those cases' own Dice. An evaluation of several labels keeps one score for each case, so a label whose masks began as a model's own on some cases has no Dice there and is “Not scored” with that reason. The comparison's **Results** show the same figures, and [New label](agents.md#take-a-label-from-first-annotations-to-a-local-model) reads a comparison of a label's trained version the same way, whether it started the comparison or this page did. New label alone also asks that the cases left to a specialist make up the patient groups its run needs, and otherwise gives the specialist no score. `GET /api/projects/{project_id}/evaluation-readings` returns each evaluation as it is read.

SAM 2.1, MedSAM2 and their fine-tuned versions are scored from boxes derived from the reference and compared only with each other; see the [`box-v1` prompt protocol](providers.md#sam-21-and-medsam2-fine-tuning). nnInteractive cannot be scored.

Choose an active fixed set when one is available. With no active set, the comparison uses the validation samples saved with the model to evaluate, then falls back to accepted project validation cases if the run has none.

If training used every case, choose **Import evaluation data** and supply images and labels from independent patients or slides. The page keeps both models selected and checks the imported set. Reviewing the training cases again cannot make them independent. For a new model, choose **Create percentage-based set** before the first training run to reserve cases for later comparisons. Cases the set leaves for training stay available to Rank cases, Generate masks and label import. A later image, DICOM series or video clip of a patient the set already divided joins that patient's use.

**Save evaluation references** publishes corrected or expanded labels. Pending reviews or incomplete coverage block publication.

**Manage evaluation sets** supports rename, archive, restore and case inspection. Select existing cases in Datasets before adding them. **Add N selected samples** lists the cases and asks for confirmation; they and all samples of the same patient or slide become evaluation-only and cannot return to training. Creating a set from selected cases is refused if any of them was already used for training. Whole slides do not join evaluation sets, which need references for complete images: a selection with a slide is refused, percentage-based sets leave slides out, and a slide of a patient that a set already holds is kept out of training with that patient without adding references. To score a model on slides, use the model's own evaluation split. Archiving or deleting a set does not release evaluation reservations; sets with saved references cannot be deleted.

Below the comparison, each model that has a score is one card. A model with several scored versions has a **Version** menu of them and shows the newest. The card shows mean Dice for both models and the candidate’s lowest case score when available. **Difference** subtracts the baseline mean from the candidate mean and is omitted when a case was excluded. **Inspect cases** opens the comparison job and its paired error maps. The overview, assistant and results use the same rules for excluding a model’s own masks. An excluded case score reads “Not scored” and the preview remains available.

An explicit request through the assistant or the promotion API checks the saved evaluation again before changing defaults. If a label’s passing score used a reference that began as a mask of either model, compare again on independent references. For a training setup created by **New label**, the current per-case minimum also applies. A nonzero minimum requires a single-label comparison with per-case scores. The saved evaluation and its original threshold results are unchanged. The evaluation readings API lists additional reasons by label in `promotion_blockers`.

Known training lineage and duplicate images are excluded. Project reservations cannot establish whether a base model saw public data during upstream pretraining.

## Results and logs

[Training results](assets/training.png) · [Case comparison](assets/comparison.png)

Models trained from the same setup have version labels such as **v1** and **v2**. Check the version before choosing a model or comparing results.

**Activity → View logs** shows job progress; **Download full log** exports events. **Results** shows losses, model/checkpoint information and available evaluation scores; **Download report** exports JSON. A score measured from prompts is shown with its prompt protocol and, for volumes, the intensity range used.

Dice/IoU pool voxel counts per foreground label. Mean Dice averages those label scores. Runs without evaluation have no held-out score. A failed evaluation keeps the completed checkpoint; **Retry evaluation** retries scoring. Cancelled training publishes no incomplete checkpoint.

Open **Overview → Recent model comparisons → Results** or the comparison job in **Activity**. New comparisons list held-out cases by increasing candidate Dice. A case score pools all evaluated foreground labels and samples for that source. Correctly labeled foreground contributes to the intersection. Unreviewed pixels are ignored. A dash means the reference and prediction both lack foreground.

The left preview shows the candidate and the right shows the baseline on the same reference. For sources with several samples the preview uses the sample with the most candidate errors. For a volume it shows the source K slice with the most errors. The reduced previews show mask differences only. Use the legend to distinguish matches, missed or extra foreground, incorrect labels and ignored pixels. Viewer links open the current source revision, which can be newer than the scored reference.

## Learn from corrections

Managers can open **Overview → Correction analytics**, which ranks accepted cases by the largest changes to a model preview. For submissions linked to a single-model proposal, the table shows how much foreground changed relative to the foreground union for each inspected target. Viewer-reported edit counts and time are optional. Results cover current accepted masks and exclude connected validation and evaluation groups.

Use the priorities to select cases from distinct groups for further training; managers can preselect them while keeping evaluation and validation groups separate. Model suggestions require at least two models with three comparable cases each for the label. Case mix and prompts can differ. Use held-out evaluation to measure accuracy.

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
