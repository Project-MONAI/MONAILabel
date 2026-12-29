# Assistant prompts

Send one prompt at a time. Follow the lines marked with `#` in the indicated viewer or workspace. Inspect each result before submission or acceptance. For saved reviews, [check the proposed decision](annotation.md#review-annotations) in **Reviews** before confirming. Hosted models can send data to a provider and incur charges. Check [model access](providers.md#hosted-presets) before using them. A prompt that names GPT Astra works the same with the name of whichever hosted vision model the project has, such as Claude Fable or Gemini.

## Radiology

### CT spleen — annotate, review and fine-tune

```text
# 1. Workspace — import and annotate

Create a project called "Radiology".

Import Decathlon Spleen: 80% images only, 20% with evaluation labels.

Annotate spleen in 3 images with VISTA3D; submit for review.

Annotate spleen in 2 images with TotalSegmentator CT; submit for review.

# 2. Reviews → open the first pending review in OHIF

Clear the spleen annotation on the current slice.

Annotate the spleen on the current slice using GPT Astra.

Accept my corrected segmentation.

# 3. Datasets → open an unannotated CT in Slicer

Start nnInteractive for spleen.

# Add +/− points, then press Update volume

Submit this annotation for review.

# Open another unannotated CT in Slicer

Draw a spleen box with nnInteractive.

# Click two opposite corners, then press Update volume

Submit this annotation for review.

# 4. Reviews — after inspecting the remaining masks

Accept all pending reviews.

# 5. Workspace — fine-tune and compare

List all training recipes.

Based on VISTA3D, create model "VISTA3D-Spleen" for spleen.

Fine-tune VISTA3D-Spleen on approved masks; use the fixed evaluation set.

Compare VISTA3D-Spleen with VISTA3D on the fixed evaluation set.

# 6. Datasets → open an unannotated case in OHIF

Segment the spleen in the whole volume using VISTA3D-Spleen.

# 7. Workspace — open New label for the label

Open New label for spleen.
```

The last prompt opens [New label](agents.md#take-a-label-from-first-annotations-to-a-local-model) and says where the label stands and whether it goes on by itself. It starts nothing: a manager confirms Start there, and New label then takes each next step itself and waits only for the people who review. For a label that already goes on by itself the workspace opens the [Agents page](agents.md#the-agents-page) on that label in place of the dialog.

### nnU-Net v2 — CT lung tumors

Train lung tumor segmentation from supplied CT labels. The Decathlon Lung archive is about 9 GB.

```text
# 1. Workspace — import labeled CT cases

Create a project called "Lung tumors".

Import all Decathlon Lung images with labels; reserve 20% for evaluation.

# 2. Reviews — inspect the imported training masks

Accept all pending reviews.

# 3. Workspace — train and compare

Create CT nnU-Net v2 model "Lung nnU-Net" for all imported labels.

Train Lung nnU-Net for 1000 epochs, 250 steps each; use the fixed evaluation set.

Compare Lung nnU-Net with VISTA3D on the fixed evaluation set.

Show the comparison results.
```

The reserve is held out from nnU-Net. [VISTA3D's training sources](https://github.com/Project-MONAI/VISTA/blob/main/vista3d/data/make_datalists.py) include Decathlon Lung, so the comparison cannot establish independent performance for VISTA3D.

### nnU-Net v2 — MRI prostate zones

Train peripheral and transition zone segmentation using the T2 sequence from [Decathlon Prostate](http://medicaldecathlon.com/). The archive is about 240 MB.

```text
# 1. Workspace — import labeled T2 MRI cases

Create a project called "Prostate zones".

Import all Decathlon Prostate T2 images with labels; reserve 20% for evaluation.

# 2. Reviews — inspect the imported training masks

Accept all pending reviews.

# 3. Workspace — train and evaluate

Create MRI nnU-Net v2 model "Prostate nnU-Net" for all imported labels.

Train Prostate nnU-Net for 500 epochs, 250 steps each; use the fixed evaluation set.

Show the evaluation results for Prostate nnU-Net.
```

Both nnU-Net examples use all labeled cases. Inspect predictions and per-class scores after training; these starting budgets do not guarantee model quality.

## Pathology

```text
# 1. Workspace — import

Create a project called "Pathology".

Import the OpenSlide pathology sample.

# 2. Datasets → open the sample in QuPath and select a small region

Segment nuclei in the selected region using GPT Astra.

Submit this annotation for review.

# 3. Reviews — after inspecting the submitted region

Accept all pending reviews.

# 4. Workspace — train

Create a U-Net model named "Nuclei U-Net" for nuclei.

Train Nuclei U-Net with approved samples.

# 5. Datasets → open the sample in QuPath and select a new, non-overlapping region

Segment nuclei in the selected region using Nuclei U-Net.
```

## Endoscopy

```text
# 1. Workspace — import

Create a project called "Endoscopy".

Import the HyperKvasir tool-tracking sample.

# 2. Datasets → open the clip in CVAT and select a frame with the snare

Segment the snare and track it for 16 frames using GPT Astra.

Submit this annotation for review.

# 3. Reviews — after inspecting the tracked frames

Accept all pending reviews.

# 4. Workspace — train

Create a U-Net model named "Snare U-Net" for snare.

Train Snare U-Net with approved samples.

# 5. Datasets → open the clip in CVAT on an untracked frame, with no track selected

Segment the snare on this frame using Snare U-Net.
```

The pathology and endoscopy examples train without an evaluation score. Independent evaluation needs separate slides or procedures. See [learning options](workflows.md#train-a-model). For labeled TNBC nuclei and Kvasir-Instrument samples, see [sample datasets](datasets.md#sample-datasets).
