# Roadmap

The following work is not yet complete:

| Area | Remaining work |
| --- | --- |
| Project agents | Benchmark case selection on independent cohorts, evaluate learned embeddings and measure correction time against a randomized baseline. [New label](agents.md#take-a-label-from-first-annotations-to-a-local-model) works on volumes only: ordinary 2D images, whole slides and video remain, as does a measurement on more labels of how much review time a hosted check saves. **Promote eligible targets** on the Models page does not read New label's floor for each held-out case |
| Coordinator | More long-conversation checks, including ambiguous commands that depend on earlier turns; a request that names a model or training setup that does not exist can still reach another one with a small model; repeated trials in the prompt checks, because Lightning can answer the same prompt differently from one run to the next; prompts of the regression set that the local models do not answer yet; Nano 4B/9B remain experimental, and a small wording change in a skill can change their answer to an unrelated prompt |
| Pathology | Whole slides: one object per nucleus from an annotated area, region work at reduced magnification, drawing regions in the web page, evaluation sets and cell-type classification on slides, JPEG 2000 and fluorescence slides. Cell types shown in the web page, dedicated nuclei providers and training recipes |
| Video | Confirming that a lost target is truly absent so those frames can train as background, separate pixel-mask objects of one label, continuing a pixel mask from a later frame and converting between polygon tracks and pixel masks, additional trackers, tracking evaluation, external CVAT account provisioning |
| Editing | Record [per-label coverage](annotation.md#inspect-one-label-at-a-time) for whole slides and video, extend box and ROI undo, and recover native scenes and interaction history. Correction time and edit counts are not kept for regions of an image or a slide, and the coverage form does not send those of a saved draft |
| Interactive segmentation | Native volumetric box prompts for compatible checkpoints and persistent interaction history across restarts. QuPath has points and boxes only, because no pathology model here takes scribbles or a lasso |
| Learning | nnInteractive fine-tuning, which waits for upstream training code; volume and video propagation with fine-tuned SAM versions; arbitrary network/transform onboarding, windowed volume evaluation with slice-only models; an optional step in the U-Net recipe that keeps only a label's largest connected piece |
| Interoperability | Standard terminology mappings for exported segments, PACS upload, XNAT integration |
| Deployment | [Training workers](workflows.md#training-workers) run training only: remote inference, interactive prompts and evaluation, choosing a worker by load or GPU memory, keeping queued runs across a server restart, autoscaling and a worker install without the server package remain; hardware-accelerated browser desktops, physical tablet/browser validation |
| DGX Spark | Broader device/model validation and Slicer extension coverage; [Slicer currently requires an explicit native build](spark.md#native-slicer) |

Native Windows/macOS installation and viewer validation are deferred. The release focus is Linux workstations and DGX Spark servers with browser clients.
