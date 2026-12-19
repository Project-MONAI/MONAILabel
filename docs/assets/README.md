# Screenshots and credits

[Overview](overview.png) · [My Work](work.png) · [Datasets](datasets.png) · [Models](models.png) · [Reviews](reviews.png)

[Rank cases](selection.png) · [Ranked cases](ranked-cases.png) · [Generate masks](prepare.png) · [Choose masks](generated-masks.png) · [Training](training.png) · [Compare versions](comparison.png) · [Check release](release.png)

[3D Slicer](slicer.png) · [OHIF](ohif.png) · [QuPath](qupath.png) · [CVAT](cvat.png)

These screenshots show MONAI Label and its viewers in disposable projects with public samples. The viewers apply windowing, cropping and segmentation overlays.

| Files | Image source and terms |
| --- | --- |
| Radiology images and thumbnails, including `slicer.png` and `ohif.png` | Medical Segmentation Decathlon Task09 Spleen, Memorial Sloan Kettering Cancer Center. The viewers show `spleen_10`; the workspace also contains cases 12, 13, 14 and 16. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); [dataset](http://medicaldecathlon.com/), [Antonelli et al.](https://doi.org/10.1038/s41467-022-30695-9). The displayed CT images and adaptations retain these terms. |
| `qupath.png` | `CMU-1-Small-Region.svs` from [OpenSlide's Aperio test data](https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/), CC0. |
| `cvat.png` | HyperKvasir snare video `99b387e7-d07b-4268-9226-4df450c2a198`, Borgli et al. [Source record](https://osf.io/mh9sj/), CC BY-NC 4.0; [paper](https://doi.org/10.1038/s41597-020-00622-y). The displayed frame and adaptation retain the noncommercial terms. |

Other PNGs show MONAI Label's workspace interface. Viewer names and logos identify their respective projects. See [third-party notices](../../THIRD_PARTY_NOTICES.md). These image terms do not change the Apache-2.0 license of MONAI Label's code.

The training and comparison views show two versions of a local 3D U-Net trained on two CT scans and validated on one held-out scan. The scores illustrate the workflow. One scan cannot establish model performance. The CVAT example combines a scripted assistant response with local SAM 2.1 tracking.
