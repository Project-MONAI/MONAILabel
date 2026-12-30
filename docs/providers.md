# Model providers and training recipes

## Bring your own vision model

In **Models → Annotation**, choose **Details** on a hosted model's card to open its window, which has the model ID and **Inference URL**. To connect another model, open **Add model → Use a hosted vision model**, choose a service, load its compatible models, select one and give it a project name. The form opens on a service whose key the server has, and on OpenAI when it has none.

| Service | Adapter | Server key variable |
| --- | --- | --- |
| OpenAI | `openai-polygons` (Responses) | `OPENAI_API_KEY` |
| Anthropic | `anthropic-polygons` (Messages) | `ANTHROPIC_API_KEY` |
| Gemini | `openai-chat-polygons` | `GEMINI_API_KEY` |
| NVIDIA | Responses or Chat Completions, from catalog mode | `NV_INFERENCE_API_KEY` |

For the NVIDIA gateway, select **NVIDIA gateway → Open NVIDIA Inference Hub** in the model form or [open Inference Hub](https://inference.nvidia.com/) directly. Sign in with NVIDIA SSO. MONAI Label uses `https://inference-api.nvidia.com/v1/models` to list models available to the key.

For Claude through NVIDIA, open **Add model → Use a hosted vision model → NVIDIA gateway**. The picker includes Claude Sonnet 5.6 and Opus 5.6 when the account lists a compatible route. A route listed only in `completion` mode is excluded. Connections added here are separate from the Claude Fable preset. To use one for a label, choose it under [**New label → Advanced → Hosted vision**](agents.md#going-on-by-itself).

Alternatively, save an encrypted project key in the import form. Rotate it under **Models → API keys**. Imported models retain their endpoint and credential reference. Names must be unique within the project; duplicate connections are marked **Already added**.

Discovery requires image input and structured annotation output. NVIDIA shows the two newest versions per family, keeping hosting routes separate. Project managers can import from the catalog. A workspace administrator can use **Connect another vision API** with an explicit endpoint and model ID or connect a segmentation service. Annotation models are independent of the [conversation coordinator](coordinator.md).

### Hosted presets

**Models → Annotation** groups predefined models into **Radiology segmentation** (VISTA3D and TotalSegmentator CT/MRI), **Interactive segmentation** (nnInteractive, SAM 2.1 and MedSAM2), and **Vision-language models**. Trained project models and manually added connections have their own sections.

VISTA3D weights and derivatives are restricted to noncommercial research/evaluation. MedSAM2 weights and the versions fine-tuned from them are restricted to research/education. nnInteractive weights use CC BY-NC-SA 4.0 (noncommercial, attribution and share-alike). See [model licenses and citations](../THIRD_PARTY_NOTICES.md#downloaded-model-weights).

Every project gets the six local presets by default. Weights download on first use. Server API keys can also enable [GPT Astra](https://developers.openai.com/api/docs/models), [Claude Fable](https://platform.claude.com/docs/en/models/overview) and [Gemini](https://ai.google.dev/gemini-api/docs/models). Set the key variables listed above before starting the server. A provider must list a compatible model for that account. A key alone does not guarantee access. One key is enough and none is required: no provider and no one model is expected. Without a hosted model the local models, review and training work as usual, and what needs a hosted vision model says so: Mask check, and the first masks of a label that no local model segments.

At startup MONAI Label lists models without running inference. For each family, it chooses the newest compatible standard release across the configured gateway and direct providers. For the same release it prefers NVIDIA. For Gemini releases with the same version it prefers Carbon, Neon, Pro and Flash in that order. Preview and specialized variants are excluded. Opus connections in older projects keep their own identity. They are never substituted for Fable.

Use **Change provider** on a preset to pin that version to another available connection. The choice persists for that project and requires an idle project. **Automatic · Latest compatible** restores automatic selection. Automatic upgrades keep the old connection on historical predictions. Imported connections have fixed providers. Inference errors do not switch accounts or models.

New projects use the first connected hosted preset as the annotation default, in the order GPT Astra, Claude Fable and Gemini, and local VISTA3D when none is connected. Where neither a label's own model nor the project default applies, a request that names no model takes a connected hosted preset in the same order. A hosted model that nobody selected or named is not sent anything: the reply asks to select or name a model. When annotating in a viewer, the selected model takes priority over the project default. Name another model in the prompt to use it for that request only. For example, “segment spleen” keeps the selection and “segment spleen using Claude Fable” explicitly requests that model. Existing project and label choices are preserved. See [manual connection examples](../examples/models).

## Credentials and configuration

Use `token_env` or `credential_id`, never a raw key. Rotate a saved project key in **Models → API keys**. The new value applies on the next invocation. Saved DICOM sign-ins are reserved for their archive connections.

Each built-in server key works with the corresponding catalog inference URLs. For a custom service, the operator can bind a dedicated environment variable name to the exact URL in the server environment before starting MONAI Label. The mapping contains names and URLs only. Supply the key separately through the server's secret store or environment.

```bash
export MONAILABEL_MODEL_KEY_ENDPOINTS='{"MY_MODEL_API_KEY":"http://127.0.0.1:9000/predict"}'
```

The server checks the URL when registering the model and on every prediction. When upgrading, add mappings for existing custom `token_env` models before using them. Use HTTPS for remote services. This example connects to a local server.

```json
{
  "name": "My segmentation model",
  "provider": "http-mask",
  "label_ids": [0, 1, 2],
  "config": {
    "url": "http://127.0.0.1:9000/predict",
    "model": "a-pinned-model-version",
    "token_env": "MY_MODEL_API_KEY",
    "timeout": 120
  }
}
```

## HTTP mask

The adapter sends a POST with an optional bearer token:

```json
{
  "image": [[[0.1], [0.8]], [[0.2], [0.9]]],
  "spatial_shape": [2, 2],
  "labels": [
    {"id": 0, "name": "Background", "color": "#000000"},
    {"id": 1, "name": "Target", "color": "#50a188"}
  ],
  "prompt": "Segment Target",
  "model": "a-pinned-model-version"
}
```

Expected response:

```json
{"mask": [[0, 1], [0, 1]]}
```

Images use `H×W×C` or `I×J×K×1` arrays. RGB values use `[0,1]`; NIfTI retains source scaling. Return an integer mask on the same spatial grid using registered class IDs. The endpoint owns normalization, weights and accelerator setup. Service-specific NIM APIs may need a wrapper.

## Hugging Face

Connect a deployed [image-segmentation endpoint](https://huggingface.co/docs/inference-providers/tasks/image-segmentation). The adapter sends PNG bytes and expects `{label, mask, score}` items with base64 binary PNG masks. Configure `label_map` from returned names to project IDs. Unknown labels, changed dimensions and overlapping classes are rejected. A Hub repository ID alone does not install a runtime.

## Vision API adapters

| Adapter | Request | Output budget |
| --- | --- | --- |
| OpenAI Responses | Image input and strict polygon JSON schema | `max_output_tokens` |
| OpenAI-compatible Chat Completions | Image messages and `response_format.json_schema` at a full `/chat/completions` URL | `max_completion_tokens`, or configured `max_tokens_field` |
| Anthropic Messages | PNG image blocks and `output_config.format` at `/v1/messages` | `max_tokens` |

`max_output_tokens` in model configuration maps to the field above. `reasoning_effort` is supported only by compatible adapters; Anthropic rejects GPT-specific settings. Gemini uses `max_tokens` at `https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`.

For Bedrock Claude routes using Chat Completions, the adapter expresses unsupported numeric, length and array limits in schema descriptions. MONAI Label enforces the original limits when it reads the result. See the [Bedrock structured output requirements](https://docs.aws.amazon.com/bedrock/latest/userguide/structured-output.html).

For Gemini model IDs, including gateway routes, array upper limits are sent as schema descriptions instead of `maxItems` constraints. Large nested array limits can cause Gemini to reject an otherwise valid request with HTTP 400. MONAI Label still validates the full contract locally, including the maximum of 64 polygons and 512 points per polygon. See [Google's schema complexity guidance](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/capabilities/control-generated-output#considerations).

Polygon coordinates use original 2D image pixels. Polygons are filled at pixel centres, so a pixel on a polygon's right or bottom edge is outside it. Refused, incomplete, malformed, out-of-bounds or conflicting output fails validation without applying a partial result.

HTTP 503 means the upstream provider or gateway is temporarily unavailable; retry the annotation shortly. Requests are not automatically retried or switched to another provider, and raw provider error bodies are withheld because they can contain credentials.

The same three adapters answer a [mask check](agents.md#check-generated-masks-with-a-vision-model). Each request carries one PNG image of one slice, cropped to the label's extent in the case plus 40 pixels and enlarged up to four times: the plain window on the left and, after a black gap, the same window with the label's outline in yellow and a light yellow tint. A CT slice whose label is soft tissue is shown at a soft-tissue window from -150 to 250 Hounsfield units. Any other volume slice is shown between the 2nd and 98th percentiles of the intensities in and near the label on that slice. A slice is turned to the radiological convention when every axis of the volume follows one anatomical direction. The text names the label, its note from the annotation guide, how the slice is laid out and the size of one panel. The answer must match a strict schema: a verdict (`correct` or `needs_correction`), problems from a fixed list, whether the label is visible, a one-sentence explanation of at most 400 characters and, for a slice that needs correction, the label's outline as polygons in pixels of the left panel, counted from that panel's top-left corner. Both panels show the same window. An outline that lies wholly in the right panel, counted from the left edge of the whole image, is read as the same drawing and moved back by one panel and the gap. Any other outline with a corner outside the panel is left out and the verdict stands without it. It is not asked for a confidence. A correct slice is kept as `looks_right`. A refusal, a cut-off answer or one that does not match or contradicts itself becomes `cannot_tell` with a fixed reason, and the provider's own text is discarded. An answer contradicts itself when it calls a slice correct and says the label is visible where nothing is annotated, or not visible where something is. The corrected outline is returned to the caller in pixels of the slice, and the mask check does not store it. When a person asks the check to [correct what it flags](agents.md#correct-what-the-check-flags), the box around the outline prompts one of the project's [interactive segmentation models](#hosted-presets) on that slice, and the slice as that model drew it is sent through the same adapter, with the same presentation and at the display window of the first picture, for a second answer. Only the box is kept with the advice. A request that fails raises an error that says whether the next slice could be answered. The instructions, the presentation of the image and the answer schema are defined together at the top of `monailabel.providers.mask_review`.

The same three adapters locate a label for the [first masks of a label](agents.md#make-the-first-masks-of-a-label-with-a-hosted-vision-model). Each request carries one PNG image of one whole K slice and nothing else of the case. A CT volume, recognised by values as low as air, is shown at the soft-tissue window from -150 to 250 Hounsfield units, and any other volume between the 0.5 and 99.5 percentiles of its intensities. A slice is turned to the radiological convention when every axis of the volume follows one anatomical direction. A slice whose longer side is under 512 pixels is enlarged by a whole factor of at most four, and one whose longer side is over 1,024 pixels is reduced to that. The text names the label, its note from the annotation guide and how the slice is laid out. To find the label, the model returns up to 8 boxes as `box_2d`, which is `[ymin, xmin, ymax, xmax]` in thousandths of the image, or an empty list when the label is not visible. The box around all of them is the label's box on that slice. For the boxes that prompt the local model, a GPT or Claude model is asked for the label's outline as polygons in pixels of the sent image, because the box around an outline is tighter than a box it states. Only that box is kept. A Gemini model is asked for boxes both times, in the detection format it was trained on, and a slice it has already answered is not sent again. A refusal, a cut-off answer, an answer that does not match the strict schema, a box without height or width and an outline with a corner outside the image are no answer for that slice, and the provider's own text is discarded. A request that fails raises an error that says whether the next slice could be answered. With **Outline every slice**, each slice goes through the polygon request described above with the label's name and guide note. The instructions, the image and the answer schemas are defined together in `monailabel.providers.localization`.

Volume requests with 2D models require an explicit slice and intensity window. `AnnotateRequest.all_slices=true` iterates the selected source axis and publishes only after every plane succeeds. Lossless `orientation` transforms support transpose and row/column flips; rotations requiring resampling are rejected. Results are restored to the source grid before merging.

References: [OpenAI image input](https://developers.openai.com/api/docs/guides/images-vision), [OpenAI structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs), [Anthropic structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs), [Gemini compatibility](https://ai.google.dev/gemini-api/docs/openai).

## TotalSegmentator CT and MRI

Both models are available under **Models**: CT supports 117 labels and MRI supports 50. Select the model matching the scan modality. They use the upstream 3 mm checkpoints; predictions return on the original image grid. Weights download on first use and are checksum-verified under `MONAILABEL_MODELS_DIR` (the workspace model cache by default). Inference stays local and upstream usage telemetry is disabled.

Choose **Create project model**, or use chat after accepting annotation reviews:

```text
Fine-tune TotalSegmentator CT for spleen and liver as "Abdominal CT".

Fine-tune TotalSegmentator MRI for prostate as "Prostate MRI".

Continue training Prostate MRI.
```

Fine-tuning uses the original nnU-Net architecture and preprocessing, with the reviewed labels defining the loss. Unreviewed voxels are excluded. Training saves new weights and optimizer state with parent lineage; base weights remain unchanged. Epochs, steps, batch size and learning rate are optional run settings. Scratch training and changing the base resolution are unavailable for these recipes.

Use [sample datasets](datasets.md#try-totalsegmentator) for annotation and training practice. Public TotalSegmentator collections include upstream development data and cannot evaluate TotalSegmentator or its descendants as independent references.

The supported tasks and checkpoints use Apache-2.0. Cite the [CT paper](https://doi.org/10.1148/ryai.230024), [MRI paper](https://doi.org/10.1148/radiol.241613) for MRI, and [nnU-Net](https://doi.org/10.1038/s41592-020-01008-z). See [third-party notices](../THIRD_PARTY_NOTICES.md).

## nnU-Net v2

Choose **Add a model → Train a project model → nnU-Net v2**, select CT or MRI, and choose your targets. Use single-channel 3D scans with consistent acquisition type; MRI models should use one sequence. Useful targets include CT liver tumors and MRI prostate zones with corresponding reviewed masks.

nnU-Net plans spacing, normalization, patch and batch sizes, and the network from training cases using the upstream [ResEnc L preset](https://github.com/MIC-DKFZ/nnUNet/blob/v2.6.4/documentation/resenc_presets.md). MONAI handles planning/preprocessing through `nnUNetV2Runner`; nnU-Net trains one `3d_fullres` configuration. Validation and independent evaluation cases remain outside planning and optimization. MONAI Label scores the final checkpoint on the selected held-out references. No cross-validation ensemble or automatic best-checkpoint selection is performed.

```text
Create CT nnU-Net v2 model "Liver specialist" for liver and tumor.

Train Liver specialist on approved masks; use the fixed evaluation set.

Continue training Liver specialist.
```

The default is a short run of 20 epochs × 32 updates. Training uses SGD/Nesterov and a polynomial learning-rate schedule starting at 0.01. Request longer runs in chat or **Start training → Training settings**. The [example prompts](prompts.md#radiology) use 1,000 × 250 for CT lung tumors and 500 × 250 for MRI prostate zones, with all labeled cases and 20% held out. Assess per-class Dice/IoU and inspect predictions before using a trained model.

CT lung tumor models can be compared with VISTA3D using its explicit [lung tumor class (23)](https://huggingface.co/MONAI/vista3d/blob/c6dbe159632a4767696e09f91d74d729b82e73e6/docs/labels.json). VISTA3D is a CT model and does not provide MRI prostate-zone classes. Its upstream training sources include Decathlon Lung; use independently sourced cases for an independent benchmark.

Training preserves geometry and excludes unreviewed voxels from loss. Checkpoints retain the preprocessing plan, class mapping, normalization, weights and optimizer. Continue keeps the parent's plan and optimizer; fine-tuning a project checkpoint keeps its plan and weights with a fresh optimizer. Both publish a new version. Modality and target mapping must match the parent.

Multi-sequence MRI, arbitrary upstream checkpoint imports and ensembles are not supported. See the [nnU-Net documentation](https://github.com/MIC-DKFZ/nnUNet) and [license and citation](../THIRD_PARTY_NOTICES.md#nnu-net-v2).

## SAM 2.1 and MedSAM2 fine-tuning

Choose **Add a model → Train a project model**, select **SAM 2.1 · prompted fine-tuning** or **MedSAM2 · prompted fine-tuning**, name the model and choose its labels, or create the setup in chat. The setup starts from the read-only base model. Start the run with **Start training** or in chat.

```text
Create a SAM 2.1 model "Lesion prompts" for lesion.

Train Lesion prompts on approved masks.

Continue training Lesion prompts.
```

Fine-tuning trains the mask decoder and prompt encoder. The image encoder and the memory modules used for propagation keep the base weights. Each training example is one 2D image, region or video frame, or one K slice of a volume, with one reviewed label and a simulated prompt: a jittered box or a single click, followed by two corrective clicks where the predicted mask is wrong. Unreviewed pixels are excluded from the loss and from the corrective clicks. SAM 2.1 trains on 2D images, regions, video frames and volume slices; MedSAM2 trains on volume slices only, and a MedSAM2 run or comparison whose training or held-out cases include 2D images is refused before a job is queued. Volume slices are scaled to the optional **Image intensity range** or, when it is blank, to each volume's 0.5 to 99.5 percentile range.

The default is a short run of 6 epochs × 25 updates with batches of 8 and a learning rate of 0.0001. Epochs, steps, batch size, learning rate, weight decay, seed and the intensity range are optional run settings. Training from scratch is unavailable. Fine-tuning starts from the base model or from a project version with a fresh optimizer; continuing resumes a project version with its optimizer. Both publish a new version with parent lineage.

A version stores the trained tensors and optimizer state, not a copy of the base, together with the repository, revision and SHA-256 of its base. The base checkpoint is never modified. Loading checks that the installed base has that revision and checksum and accepts only tensor data with exactly the trained names, shapes and types. Anything else is refused; the base model is never used in place of a version that cannot be loaded.

A fine-tuned version segments one image, region, frame or slice from box and point prompts. Propagation through a volume or a video is refused with a message naming the base model, which still propagates.

Held-out evaluation of SAM models uses the `box-v1` prompt protocol. For each label, on each image or K slice where the accepted reference contains it, the model receives one tight box around the reference and returns a single mask. No points or jitter are used, and slices without the label get no prompt. Where masks of several labels overlap, the lower label ID keeps the pixel. Volumes are shown at the fixed intensity range of the evaluated version when it has one and at each volume's 0.5 to 99.5 percentile range otherwise. Training reports and comparisons show the protocol and intensity range with the score; chat listings name the protocol. These scores describe box-prompted quality, not automatic segmentation.

Compare a fine-tuned version with its base model, or with another version, as for other recipes. A comparison between a SAM model and a model that runs without prompts is refused because their scores are measured differently. So is a comparison between versions fine-tuned at different intensity ranges. The API refuses a promotion from an evaluation that did not use the current protocol.

Versions fine-tuned from MedSAM2 keep its research and education terms, shown in the model's window for each version. SAM 2.1 weights use Apache-2.0. nnInteractive fine-tuning waits for upstream training code; nnInteractive remains inference only. See [model licenses and citations](../THIRD_PARTY_NOTICES.md#downloaded-model-weights).

## Adding a provider or training recipe

1. Implement `Segmenter.predict` or `Trainer.train` from `core/ports.py`.
2. Validate configuration, dimensions, geometry and labels.
3. In a local PyTorch runtime, take the device from `gpu.device()` in `core/gpu.py` before any work starts. It returns the GPU and refuses with one message when PyTorch cannot access one.
4. Register the provider in `server/models/service.py` or the recipe in `server/recipes.py`.
5. Record model state and training lineage; keep weights in artifacts or the runtime cache.
6. Test output validation, cancellation and held-out evaluation.

For catalog discovery, add verified IDs to `providers/catalog/compatibility.py` after checking image input, structured output and transport support.

Training recipes are 2D/3D `monai-unet`, `nnunet-v2`, `vista3d`, `totalsegmentator-ct` / `totalsegmentator-mr` fine-tuning, `sam2` / `medsam2` prompted fine-tuning, and `pixel-gaussian`. `pixel-gaussian` is a small intensity baseline for checking the learning workflow: the API trains it by name, and the workspace does not list it among a project's recipes. It continues with previously unseen accepted cases; fine-tuning halves parent statistics before adding cases. Changed labels on previously trained cases require scratch retraining.
