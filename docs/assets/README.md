# Screenshots, demo video and credits

[Overview](overview.png) · [My Work](work.png) · [Agents](agents.png) · [One run](agent-run.png) · [Datasets](datasets.png) · [Models](models.png) · [A model's window](model-window.png) · [Reviews](reviews.png)

[Rank cases](selection.png) · [Ranked cases](ranked-cases.png) · [Generate masks](prepare.png) · [Choose masks](generated-masks.png) · [Training](training.png) · [Compare versions](comparison.png) · [Check release](release.png)

[New label](new-label.png) · [Mask check](mask-check.png)

[3D Slicer](slicer.png) · [OHIF](ohif.png) · [QuPath](qupath.png) · [CVAT](cvat.png)

These screenshots show MONAI Label and its viewers in disposable projects with public samples. The viewers apply windowing, cropping and segmentation overlays.

| Files | Image source and terms |
| --- | --- |
| Radiology images and thumbnails, including `slicer.png` and `ohif.png` | Medical Segmentation Decathlon Task09 Spleen, Memorial Sloan Kettering Cancer Center. The viewers show `spleen_10`; the workspace also contains cases 12, 13, 14 and 16. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); [dataset](http://medicaldecathlon.com/), [Antonelli et al.](https://doi.org/10.1038/s41467-022-30695-9), [Simpson et al.](https://arxiv.org/abs/1902.09063). The displayed CT images and adaptations retain these terms. |
| `comparison.png` | Error maps of one slice of `spleen_10` from the same dataset, one for each model; the same terms apply. |
| `qupath.png` | `CMU-1.svs`, a whole slide from [OpenSlide's Aperio test data](https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/), CC0; [Goode et al.](https://doi.org/10.4103/2153-3539.119005). |
| `cvat.png` | HyperKvasir snare video `99b387e7-d07b-4268-9226-4df450c2a198`, Borgli et al. [Source record](https://osf.io/mh9sj/), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); [paper](https://doi.org/10.1038/s41597-020-00622-y). The displayed frame and adaptation retain the noncommercial terms. |

Other PNGs show MONAI Label's workspace interface. Viewer names and logos identify their respective projects: 3D Slicer, OHIF, QuPath and CVAT, with the citations they ask for in [third-party notices](../../THIRD_PARTY_NOTICES.md#citations). These image and video terms do not change the Apache-2.0 license of MONAI Label's code.

`agents.png`, `agent-run.png`, `overview.png` and `model-window.png` show one run of [New label](../agents.md#take-a-label-from-first-annotations-to-a-local-model) for a spleen label, in a project that holds the 41 labelled volumes of the Decathlon spleen task: 9 as its evaluation set and 32 for the run. VISTA3D made the masks on the workstation, **Go on by itself** was on from the start and nothing was sent to a hosted model. No person took part: a script stood in for the annotator and the reviewer with two accounts, one sends each round's generated masks to review as they are and the other accepts them. The first three are taken in the fourth round, where five generated masks wait for a person: the Agents page, the run of the label, and Overview with the project's labels and that run under **Project agents**. `model-window.png` shows the window of the run's local model after its last round, with four versions. The held-out masks began as VISTA3D's own and were accepted unchanged, so the Dice figures say how closely each version follows VISTA3D, not how accurate it is.

`ranked-cases.png` shows the ranking under **Agents → Case selection** in a copy of a workspace saved during [an earlier New label run](#the-earlier-new-label-run), in its Liver project before the label's first annotations. These five pictures name files of the Decathlon spleen task and show no image. `work.png` shows the annotator's My Work in the five-case spleen project of the other workspace pictures: one mask waits for review and three generated masks wait to be sent.

The training view shows a VISTA3D fine-tune on reviewed spleen masks, scored on one held-out scan. The comparison view scores that fine-tune against its base model on the same scan. The scores illustrate the workflow. One scan cannot establish model performance, and VISTA3D's training sources include Decathlon. The CVAT example shows a box prompt and local SAM 2.1 tracking.

`new-label.png` and `mask-check.png` show copies of workspaces saved during [an earlier New label run](#the-earlier-new-label-run). The copies are opened with the current build and served with no route to a hosted model. `new-label.png` shows the dialog for a spleen label before its check, over the run of that label: the route, the steps, and the preview of what the check would send to the hosted model, with its approval box. `mask-check.png` shows My Work after that check, with what the vision model said about each checked slice of a generated mask. Both name files of the Decathlon spleen task and show no image.

## Demo video

[Watch the MONAI Label 1.0 demo](https://github.com/user-attachments/assets/4285a710-4f6d-4bfa-b296-b46babecf0e4).

The video shows real application recordings and model inference on public samples, recorded on one workstation. Every model in it runs on that workstation, and no hosted model is connected or called. Narration is synthetic, using Microsoft Edge's en-US-GuyNeural voice. Loading intervals are trimmed. Segmentation overlays, windowing and navigation are adaptations.

The footage uses the sources credited above: spleen CT cases 10, 12, 13, 14 and 16, the whole slide and the endoscopy clip. The New label section names the 41 labelled volumes of the same spleen task and shows no image.

Retain these credits and the source terms when sharing. The Decathlon image adaptations retain CC BY-SA 4.0; the HyperKvasir excerpt and adaptations retain CC BY-NC 4.0. The complete video is not offered for unrestricted commercial reuse.

The model runs use [nnInteractive](https://github.com/MIC-DKFZ/nnInteractive) ([paper](https://arxiv.org/abs/2503.08373)), [SAM 2.1](https://github.com/facebookresearch/sam2) ([paper](https://arxiv.org/abs/2408.00714)) and [VISTA3D](https://huggingface.co/MONAI/vista3d) ([paper](https://openaccess.thecvf.com/content/CVPR2025/html/He_VISTA3D_A_Unified_Segmentation_Foundation_Model_For_3D_Medical_Imaging_CVPR_2025_paper.html)). The assistant runs on the local Nemotron Lightning model ([pinned model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/blob/cc84af2fe71647d87f4486c064f320e1e7535243/README.md)). The New label section also trains a small 3D U-Net. Model weights are not bundled with the video. See [third-party notices](../../THIRD_PARTY_NOTICES.md) for model and viewer licenses and citations.

VISTA3D's training sources include Decathlon, so its scores in the video are not an independent benchmark.

Two builds of 1.0 are on screen. Datasets, pathology and video were recorded on an earlier one, which shows the project's name above each page title and keeps the assistant panel open. Overview, annotation and review in OHIF, Generate masks, training, the New label section and the assistant were recorded later, with the panel closed until the assistant's own part.

### The New label section

After the training part, the video opens copies of three saved workspaces for a spleen label: one made before [New label](../agents.md#take-a-label-from-first-annotations-to-a-local-model) starts, and two saved during one run of it, in its fourth round and when it has nothing left to do. The project holds the 41 labelled volumes of the Decathlon spleen task: 9 as its evaluation set and 32 for the run. VISTA3D made the masks on the workstation, **Go on by itself** was on from the start and nothing was sent to a hosted model. `agents.png`, `agent-run.png`, `overview.png` and `model-window.png` show the same run.

No person took part in the run. A script stood in for the annotator and the reviewer with two accounts: one sends each round's generated masks to review as they are and the other accepts them. In the product, a person reviews every held-out case. The held-out masks began as VISTA3D's own and were accepted unchanged, so the Dice figures say how closely each version follows VISTA3D, not how accurate it is. The numbers illustrate the workflow and are not a benchmark.

- **Rounds.** Seven rounds of up to five cases. New label held out 7 of the 32 patient groups and asked for a Dice of 0.85, with every case at 0.70.
- **Versions.** Four versions of a small 3D U-Net, trained on 5, 10, 15 and 24 patient groups, scored 0.580, 0.944, 0.944 and 0.961 on the held-out cases. Their lowest cases scored 0.308, 0.746, 0.715 and 0.921.
- **What the recording does.** In the first copy it confirms **Start New label**, and VISTA3D makes five masks. In the second it sends the fourth round's five masks to review and accepts them, and New label starts training the next version. In the third it opens the form for a hosted vision model and types no key. Nothing is sent to a hosted model.

### The earlier New label run

`ranked-cases.png`, `new-label.png` and `mask-check.png` come from copies of workspaces that an earlier run of New label saved, for two labels: spleen, which a local specialist model supports, and liver, treated as a new label. That run called a hosted vision model. It was made with an earlier build, in which New label could make a trained version the label's default and annotate the remaining cases with it; New label no longer chooses a model, and people choose the trained version where a model is chosen.

No person took part in the run. A script stood in for the annotator and the reviewer, through the routes that a viewer and the Reviews page use, with two accounts: one submits and the other accepts. In the product, a person reviews every held-out case. The numbers illustrate the workflow on a handful of cases and are not a benchmark.

- **Cases.** Public CT volumes of the Decathlon spleen task credited above: 15 in the Spleen project and 30 in the Liver project, of which 27 were accepted and 3 were annotated at the end. No volume is in both projects.
- **Hosted model.** GPT-6.2 Astra at `inference-api.nvidia.com`. Images of these public cases were sent to it during the run, and none while a picture was taken. Each image is one slice, sent with the label's name and guide note; the dialog states this in the preview of every step that sends. The run made 334 requests: 76 to check spleen masks, 242 to find the liver and 16 to check liver masks.
- **Local models.** [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) ([paper](https://doi.org/10.1148/ryai.230024)) CT with its fast 3 mm weights made the first spleen masks. [MedSAM2](https://github.com/bowang-lab/MedSAM2) drew the liver masks and corrected slices that the check flagged; its weights are for research and education only. A small U-Net was trained for each label.
- **Thresholds.** Lowered so that a few cases are enough: training is proposed at 8 accepted patient groups and a comparison at 3 held-out groups, with one case per group here. The Dice floor was 0.85.
- **What the script submitted.** Spleen training cases went in as they stood after the check, and with the public reference label where the check left a slice flagged, which was 10 of 12 cases. Spleen held-out cases got the public reference label. Liver training cases were submitted as generated. Liver held-out cases got TotalSegmentator's liver mask, because these scans have no public liver label. Every liver score is therefore agreement with that model, not accuracy.
- **Spleen.** The check flagged 21 of 39 slices and a local model corrected 7. Auto-accept was tried once, on two cases, and accepted neither. The trained version scored 0.724 on three held-out cases against the specialist's 0.919, with one case at 0.004. It stays a candidate.
- **Liver.** Three versions, trained on 9, 14 and 21 patient groups, scored 0.755, 0.849 and 0.867 on 3, 4 and 6 held-out cases, against the 0.85 needed. The lowest held-out case of the third scored 0.819. It was made the label's default and annotated three more cases on the workstation, with nothing sent. Against TotalSegmentator's masks those three score 0.91, 0.53 and 0.91, and the poor one came out in many separate pieces. All three wait under Generated masks for a person, and none was accepted.
