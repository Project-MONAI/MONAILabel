# Datasets

[Datasets](assets/datasets.png)

A project takes uploaded files, series from a DICOM server, downloadable sample datasets and [video](video.md). Each sample is used for annotation and training or for evaluation only.

The list opens on **Annotation & training**. The count shows how many samples match out of the whole project. Choose **All samples** to include evaluation data. Selections persist across pages and searches. When some selected samples are outside the current page, choose **Show selected** to check the full selection before assigning, exporting or deleting files. **Clear selection** unchecks every page.

## Import files

In **Datasets → Import files**, choose **Annotation & training** or **Evaluation only**. Evaluation-only groups stay out of every model's training.

Image/label pairs match by filename. A label file has its image's name followed by `_` or `-` and `mask`, `label`, `labels`, `seg` or `segmentation`. Map foreground values under **Labels in these files**. Zero is background. Evaluation imports accept the supplied references immediately and exclude them from training. For annotation/training imports, mark labels reviewed only after inspecting them.

Use **Advanced options** for patient/slide grouping and provenance. Related cases and exact decoded-image duplicates stay together. Re-imports preserve existing annotations, and a file the project already has is reported as already in the project, not as imported. Partial failures identify cases to retry. Uploads have no total time limit; one that makes no progress for two minutes stops and can be retried.

Supported images are scalar NIfTI and bounded PNG/JPEG/TIFF/SVS; other image formats are refused. A NIfTI file is named `.nii` or `.nii.gz`; gzip compression is recognised by content under either name. 16-bit, 32-bit and floating-point PNG/TIFF images are scaled to the range of values the image uses. Labels must be integer NIfTI/PNG/TIFF maps with matching geometry. Import limits are 128 MiB per file, 256 MiB decompressed NIfTI, 67,108,864 voxels, 16,777,216 image pixels and 31 foreground labels. DICOM series come from [a DICOM server](#import-from-a-dicom-server); for video, see [video annotation](video.md).

### Whole slides

A pyramidal TIFF, BigTIFF or Aperio SVS file over the file size or pixel limit is imported as a whole slide. The server keeps the file as sent and reads it by region, so it is never decoded whole; **Datasets** lists it as **Whole slide**. A whole slide may be up to 16 GiB. Set `MONAILABEL_MAX_SLIDE_BYTES` to a whole number of bytes to change that limit, or to `0` to hold every file to the limits above; the server does not start with an invalid value. An import is refused when it would leave less than 1 GiB of free disk space. Import whole slides as **Images only**.

A whole slide needs tiled levels with 8-bit grayscale or RGB pixels, stored uncompressed or with JPEG, LZW or Deflate compression, and a reduced level of at most 16,777,216 pixels. Label and macro images in the file are ignored. Other files are refused with the reason, including JPEG 2000 tiles, 16-bit or multi-channel fluorescence images, strips instead of tiles, a single level without a pyramid, and damaged or incomplete files. Convert those to a pyramidal tiled TIFF first.

A whole slide is annotated, submitted and reviewed one region at a time [in QuPath](viewers.md#whole-slides); an area larger than one region is annotated in tiles as several regions, at most 4,096 tiles in one request. Work that needs the complete image is not available for a whole slide: annotating or importing a label map for the whole image, annotating the complete slide in one request, cell-type classification, independent readings, pinned locations, evaluation sets, and recipes that train on 3D volumes. The page leaves these actions out for a slide and the server refuses them with the reason. Batch annotation and case ranking skip slides. Regions are read at full resolution only, and the web page reviews regions but does not draw them.

### Delete samples

Deleting samples also deletes their assignments, private mask drafts, pins, readings, annotations, proposals, reviews and related activity. Labels introduced or used by those samples are removed when no remaining sample, saved model, annotation, private draft, open reading pair or viewer needs them. Their per-label defaults are removed too. Deleting every sample clears leftover unused labels, so a later import does not inherit unrelated targets from the old dataset. Empty unpublished evaluation imports are removed. A run or conversation that also covers other samples is kept without the deleted ones, unless its saved text names a deleted file. Saved learning and evaluation references still protect their source samples from deletion; training data that did not include the deleted sample is unaffected.

## Import from a DICOM server

1. Open **Datasets → Import from DICOM server**.
2. As a workspace administrator, add a backend-reachable DICOMweb endpoint, such as `http://localhost:8042/dicom-web`, and configure authentication. Project managers can select a saved connection.
3. Search by modality, date, import status, patient/accession, descriptions or exact UIDs.
4. Select series or **Import all matches**. Searches are capped at 1,000 series; refine filters if needed.

The endpoint must support QIDO `/series` search with pagination and WADO instance retrieval. PACS/DIMSE addresses and Orthanc REST roots are not DICOMweb endpoints. Credentials are encrypted in the workspace.

Activity reports imported, skipped and failed series. Cancellation retains completed imports; retries skip them. Incomplete series do not become assets.

OHIF reads imported workspace copies through authenticated DICOMweb routes; viewing no longer requires the source server. Original headers and UIDs are retained and can identify patients; [protect workspace access](security.md). Patient ID, or study ID when absent, supplies the source group. Check grouping before training/evaluation.

A series must be regular scalar single-frame CT or MR, with up to 3,000 instances and 256 MiB. Enhanced multiframe, irregular spacing, gantry tilt and unsupported decoders are rejected.

[Dataset discovery](agents.md#find-data) suggests one series per patient from a search.

An optional [Orthanc example](../deploy/dicom/compose.yaml) provides an import source. It requires a user. Set `MONAILABEL_ORTHANC_USER` and `MONAILABEL_ORTHANC_PASSWORD`, using letters and digits, before `docker compose up`. The SeriesInstanceUID import uses `MONAILABEL_ORTHANC_URL`. Include the same user in it, as in `http://USER:PASSWORD@127.0.0.1:8042`.

## Sample datasets

Open **Datasets → Sample datasets**. The ten Medical Segmentation Decathlon tasks default to **Annotation + evaluation** with 20% reserved for evaluation. Switch **Dataset use** to **Annotation & training** to import only annotation cases, including unlabeled test images where available. Choose **Evaluation only** to import just the labeled references. The default imports five samples. **All samples** imports the collection. Published labels reserved for evaluation are accepted on import and ready to use. Labels imported for annotation and training still need review. Images imported without labels add no label to the project. A manager can add one by name under [**Overview → New label**](agents.md#take-a-label-from-first-annotations-to-a-local-model).

For one import with both uses, select **Annotation + evaluation** under **Dataset use**. Leave **For annotation** on **Images only** for fresh annotation work, or choose **Images + labels** to review the published masks. Set **Reserve for evaluation (%)** and choose the automatic or an existing evaluation set. The percentage applies to the selected samples. Evaluation always includes published labels and excludes the reserved groups from training. Collections without labels or independent groups cannot use this option.

For **Decathlon · Spleen**, the five-sample quick start at 20% gives four annotation images and one labeled evaluation image. **All samples** uses the 41 cases in the labeled section, giving 32 for annotation and nine for evaluation. The first groups in the selected range are reserved for evaluation. If you already imported images, use **Advanced options → Skip this many samples** to start after them. Reusing the same range can reserve matching shared images. Existing conflicting annotations and groups used for training cannot be imported as evaluation references.

| Template | Contents | License / source |
| --- | --- | --- |
| Medical Segmentation Decathlon | [Ten CT/MRI tasks and labels](https://www.nature.com/articles/s41467-022-30695-9); labeled training and unlabeled test sections | [CC BY-SA 4.0](http://medicaldecathlon.com/dataaws/) |
| TotalSegmentator CT | 102-case sample or full archive; select up to 31 labels | [CC BY 4.0](https://zenodo.org/records/10047263) |
| Prostate MRI · Whole gland | T2/ADC MRI with PZ/TZ labels combined into one prostate mask; 240 MB | [CC BY-SA 4.0](http://medicaldecathlon.com/dataaws/) |
| TotalSegmentator MRI | 616 MRI scans with 50 labels; select up to 31; 5.1 GB | [CC BY 4.0](https://zenodo.org/records/14710732) |
| TNBC nuclei | 50 H&E patches, 11 patient groups, [binary nuclei masks](https://zenodo.org/records/1175282); 25 MB | [CC BY 4.0](https://zenodo.org/records/1175282) |
| Kvasir-Instrument | 590 endoscopy frames with [binary instrument masks](https://datasets.simula.no/kvasir-instrument/); 169 MB | [Research/education only; commercial use requires written permission](https://datasets.simula.no/kvasir-instrument/) |
| OpenSlide sample | One small pathology image without masks, for QuPath | [Source terms](https://openslide.cs.cmu.edu/download/openslide-testdata/) |
| HyperKvasir tool-tracking clip | One endoscopy video without reference tracks, for CVAT | [CC BY-NC 4.0, supplied with the OSF release](https://osf.io/mh9sj/) |

**List of labels** in the sample-dataset dialog links to the author's class reference. The MoNuSeg, CAMELYON16/17 and BACH entries link to the authors' downloads and name the papers to cite; automatic import is unavailable.

Decathlon Lung imports its published `cancer` class as `lung tumor`, matching VISTA3D's target name. Mask coverage and geometry are preserved; labels retain CC BY-SA 4.0.

The assistant imports the same templates:

```text
Import 10 spleen images from Medical Decathlon to start annotation

Import 80% of Decathlon spleen images for annotation and 20% with labels for evaluation
```

A combined percentage import uses the whole labeled section unless a count is given and rounds evaluation up to whole source groups. It is separate from each model's training split.

### Try TotalSegmentator

See the [TotalSegmentator class details](https://github.com/wasserth/TotalSegmentator#class-details) for CT/MRI labels. Under **Models**, **Details** on the model's card opens its window, where **Labels** lists the classes available in MONAI Label and finds one by name.

For CT, select **TotalSegmentator CT · 102-case sample**, import a few images, then ask:

```text
Annotate spleen and liver using TotalSegmentator CT.
```

For MRI, select **Prostate MRI · Whole gland**, **T2**, and a few images, then ask:

```text
Annotate the prostate using TotalSegmentator MRI.
```

Choose images with labels to practice reviewing references and fine-tuning. The prostate template combines Decathlon PZ/TZ masks into a whole-gland reference on the original grid; derived masks retain CC BY-SA 4.0.

The larger **TotalSegmentator MRI · 616 cases** template offers 50 labels. TotalSegmentator CT/MRI collections include upstream development data; use a separate dataset for independent evaluation of these pretrained models or their descendants.

### Labeled pathology

TNBC imports one `nuclei` class on the original pixel grid. Quick samples visit different patients first. All patches from a patient stay in the same source group.

```text
Import TNBC nuclei: 80% to annotate, 20% with evaluation labels.
```

Percentages select whole patient groups, so image counts can differ from the requested ratio. At least two groups are required. Choose images with labels to include training references, then review them before training.

Cite Naylor et al., *Segmentation of Nuclei in Histopathology Images by Deep Regression of the Distance Map*, IEEE TMI (2019), DOI [10.1109/TMI.2018.2865709](https://doi.org/10.1109/TMI.2018.2865709), and dataset DOI [10.5281/zenodo.1175282](https://doi.org/10.5281/zenodo.1175282).

### Labeled endoscopy and video

Kvasir-Instrument imports one `instrument` class. Its still images have no published patient/procedure mapping, so all frames share one conservative source group. Use the collection for training or for evaluation of a model trained elsewhere; automatic percentage splitting is unavailable.

Cite Jha et al., *Kvasir-Instrument: Diagnostic and Therapeutic Tool Segmentation Dataset in Gastrointestinal Endoscopy*, MMM (2021), DOI [10.1007/978-3-030-67835-7_19](https://doi.org/10.1007/978-3-030-67835-7_19). Follow the publisher's research/education and commercial-permission terms.

Use the [HyperKvasir clip](video.md#try-the-tool-tracking-sample) for video tracking. It has no supplied tracks; accepted polygon annotations can train a segmentation model.

### Downloads and attribution

A subset still requires downloading the full archive. Verified downloads are reused from `workspace/.cache/datasets/`; `MONAILABEL_DATASETS_DIR` overrides the location. Interrupted partial downloads restart. Re-importing preserves existing annotations and review decisions. Repeating an older evaluation import accepts unchanged published references that have no review decision.

Source links, terms, citations and checksums are retained in the catalog/import jobs. Follow the source license when reusing or redistributing data. Dataset files are not bundled in wheels or server images. See [third-party notices](../THIRD_PARTY_NOTICES.md).

## Export

Select samples in Datasets and choose **Export selected**. Choose the latest saved annotation or all saved versions, then **Prepare ZIP**. Preparation runs in the background; download the ZIP from the progress window or Activity.

The archive contains original images/videos, saved masks or tracks, and a manifest with class names, IDs and colors, source geometry, patient/slide/procedure groups, dataset use, annotation revisions and review decisions. NIfTI masks retain the source grid and affine. Region and frame-range review references retain their coverage. A whole slide is exported as its original file; the mask of each of its regions has the size of that region, is marked `mask_extent: region` in the manifest, and is placed by the region's x, y in the slide's full-resolution grid. Unsaved viewer drafts are excluded. A revision whose objects were given cell types in QuPath lists them in the manifest as `cell_types`: each has the label ID, the category, and the column `x` and row `y` of one pixel of the object it names. A revision without cell types has no such entry, so an export of a project that never classified cells is written as before.

For a release limited to reviewed work, with a dataset card and release checks, use [**Check release**](agents.md#check-a-dataset-release).

### Export a reviewed DICOM segmentation

For an original imported CT or MR series, accept a whole-volume annotation and open **Datasets → sample actions → Export DICOM SEG**. Choose **Manual** for a manually drawn mask or **Model-assisted** when a model contributed to the segmentation. The downloaded file contains source patient and study identifiers. Handle it with the same access restrictions as the original series.

The [highdicom SEG writer](https://highdicom.readthedocs.io/en/stable/seg.html) creates a binary segmentation referencing the imported source instances, including blank slices. Each nonempty label uses its project name, color and a local `99MONAI` code `L<label ID>`. Segment numbers are sequential and can differ from project label IDs. Local codes may need mapping before exchange with another system. The export does not send the file to a PACS.

The current revision must still be accepted at download. Empty masks, partial regions, display series generated from NIfTI and expanded masks exceeding 512 MiB are excluded. Use printable label names of at most 64 characters without backslashes.
