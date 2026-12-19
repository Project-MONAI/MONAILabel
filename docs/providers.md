# Provider and training contracts

## Bring your own vision model

In **Models → Annotation**, expand **Details** on a hosted model to see the model ID and **Inference URL**. To connect another model, open **Add model → Use a hosted vision model**, choose a service, load its compatible models, select one and give it a project name.

| Service | Adapter | Server key variable |
| --- | --- | --- |
| OpenAI | `openai-polygons` (Responses) | `OPENAI_API_KEY` |
| Anthropic | `anthropic-polygons` (Messages) | `ANTHROPIC_API_KEY` |
| Gemini | `openai-chat-polygons` | `GEMINI_API_KEY` |
| NVIDIA | Responses or Chat Completions, from catalog mode | `NV_INFERENCE_API_KEY` |

For the NVIDIA gateway, select **NVIDIA gateway → Open NVIDIA Inference Hub** in the model form or [open Inference Hub](https://inference.nvidia.com/) directly. Sign in with NVIDIA SSO. MONAI Label uses `https://inference-api.nvidia.com/v1/models` to list models available to the key.

Alternatively, save an encrypted project key in the import form. Rotate it under **Models → API keys**. Imported models retain their endpoint and credential reference. Names must be unique within the project; duplicate connections are marked **Already added**.

Discovery requires image input and structured annotation output. NVIDIA shows the two newest versions per family, keeping hosting routes separate. Project managers can import from the catalog. A workspace administrator can use **Connect another vision API** with an explicit endpoint and model ID or connect a segmentation service. Annotation models are independent of the [conversation coordinator](coordinator.md).

### Hosted presets

**Models → Annotation** groups predefined models into **Radiology segmentation** (VISTA3D and TotalSegmentator CT/MRI), **Interactive segmentation** (nnInteractive, SAM 2.1 and MedSAM2), and **Vision-language models**. Trained project models and manually added connections have their own sections.

VISTA3D weights and derivatives are restricted to noncommercial research/evaluation. MedSAM2 weights are restricted to research/education. nnInteractive weights use CC BY-NC-SA 4.0 (noncommercial, attribution and share-alike). See [model licenses and citations](../THIRD_PARTY_NOTICES.md#downloaded-model-weights).

All projects, including the synthetic demo, get the six local presets by default. Weights download on first use. Server API keys can also enable [GPT Astra](https://developers.openai.com/api/docs/models), [Claude Fable](https://platform.claude.com/docs/en/models/overview) and [Gemini](https://ai.google.dev/gemini-api/docs/models). Set the key variables listed above before starting the server. A provider must list a compatible model for that account. A key alone does not guarantee access.

At startup MONAI Label lists models without running inference. For each family, it chooses the newest compatible standard release across the configured gateway and direct providers. For the same release it prefers NVIDIA. For Gemini releases with the same version it prefers Carbon, Neon, Pro and Flash in that order. Preview and specialized variants are excluded. Opus connections in older projects keep their own identity. They are never substituted for Fable.

Use **Change provider** on a preset to pin that version to another available connection. The choice persists for that project and requires an idle project. **Automatic · Latest compatible** restores automatic selection. Automatic upgrades keep the old connection on historical predictions. Imported connections have fixed providers. Inference errors do not switch accounts or models.

New projects use GPT Astra as the annotation default when available and local VISTA3D otherwise. When annotating in a viewer, the selected model takes priority over the project default. Name another model in the prompt to use it for that request only. For example, “segment spleen” keeps the selection and “segment spleen using GPT Astra” explicitly requests Astra. The synthetic demo starts with local VISTA3D. Existing project and structure choices are preserved. See [manual connection examples](../examples/models).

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

For Gemini model IDs, including gateway routes, array upper limits are sent as schema descriptions instead of `maxItems` constraints. Large nested array limits can cause Gemini to reject an otherwise valid request with HTTP 400. MONAI Label still validates the full contract locally, including the maximum of 64 polygons and 512 points per polygon. See [Google's schema complexity guidance](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/capabilities/control-generated-output#considerations).

Polygon coordinates use original 2D image pixels. Refused, incomplete, malformed, out-of-bounds or conflicting output fails validation without applying a partial result.

HTTP 503 means the upstream provider or gateway is temporarily unavailable; retry the annotation shortly. Requests are not automatically retried or switched to another provider, and raw provider error bodies are withheld because they can contain credentials.

Volume requests with 2D models require an explicit slice and intensity window. `AnnotateRequest.all_slices=true` iterates the selected source axis and publishes only after every plane succeeds. Lossless `orientation` transforms support transpose and row/column flips; rotations requiring resampling are rejected. Results are restored to the source grid before merging.

References: [OpenAI image input](https://developers.openai.com/api/docs/guides/images-vision), [OpenAI structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs), [Anthropic structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs), [Gemini compatibility](https://ai.google.dev/gemini-api/docs/openai).

## TotalSegmentator CT and MRI

Both models are available under **Models**: CT supports 117 structures and MRI supports 50. Select the model matching the scan modality. They use the upstream 3 mm checkpoints; predictions return on the original image grid. Weights download on first use and are checksum-verified under `MONAILABEL_MODELS_DIR` (the workspace model cache by default). Inference stays local and upstream usage telemetry is disabled.

Choose **Create project model**, or use chat after accepting annotation reviews:

```text
Fine-tune TotalSegmentator CT for spleen and liver as "Abdominal CT".

Fine-tune TotalSegmentator MRI for prostate as "Prostate MRI".

Continue training Prostate MRI.
```

Fine-tuning uses the original nnU-Net architecture and preprocessing, with the reviewed structures defining the loss. Unreviewed voxels are excluded. Training saves new weights and optimizer state with parent lineage; base weights remain unchanged. Epochs, steps, batch size and learning rate are optional run settings. Scratch training and changing the base resolution are unavailable for these recipes.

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

The default is a short run of 20 epochs × 32 updates. Training uses SGD/Nesterov and a polynomial learning-rate schedule starting at 0.01. Request longer runs in chat or **Start training → Training settings**. The README uses 1,000 × 250 for CT lung tumors and 500 × 250 for MRI prostate zones, with all labeled cases and 20% held out. Assess per-class Dice/IoU and inspect predictions before using a trained model.

CT lung tumor models can be compared with VISTA3D using its explicit [lung tumor class (23)](https://huggingface.co/MONAI/vista3d/blob/c6dbe159632a4767696e09f91d74d729b82e73e6/docs/labels.json). VISTA3D is a CT model and does not provide MRI prostate-zone classes. Its upstream training sources include Decathlon Lung; use independently sourced cases for an independent benchmark.

Training preserves geometry and excludes unreviewed voxels from loss. Checkpoints retain the preprocessing plan, class mapping, normalization, weights and optimizer. Continue keeps the parent's plan and optimizer; fine-tuning a project checkpoint keeps its plan and weights with a fresh optimizer. Both publish a new version. Modality and target mapping must match the parent.

Multi-sequence MRI, arbitrary upstream checkpoint imports and ensembles are not supported. See the [nnU-Net documentation](https://github.com/MIC-DKFZ/nnUNet) and [license and citation](../THIRD_PARTY_NOTICES.md#nnu-net-v2).

## Adding a provider or training recipe

1. Implement `Segmenter.predict` or `Trainer.train` from `core/ports.py`.
2. Validate configuration, dimensions, geometry and labels.
3. Register the provider in `server/models/service.py` or the recipe in `server/recipes.py`.
4. Record model state and training lineage; keep weights in artifacts or the runtime cache.
5. Test output validation, cancellation and held-out evaluation.

For catalog discovery, add verified IDs to `providers/catalog/compatibility.py` after checking image input, structured output and transport support.

Training recipes are 2D/3D `monai-unet`, `nnunet-v2`, `vista3d`, `totalsegmentator-ct` / `totalsegmentator-mr` fine-tuning, and `pixel-gaussian`. The Gaussian baseline continues with previously unseen accepted cases; fine-tuning halves parent statistics before adding cases. Changed labels on previously trained cases require scratch retraining.
