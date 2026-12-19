# Verification

Use disposable workspaces for mutation and viewer tests. Never run a second server against an active workspace. Run the standard [development checks](../AGENTS.md#development) and JavaScript tests:

```bash
node --test tests/web/*.mjs
```

CI audits both lockfiles for Python 3.12 and 3.13 on Linux x86-64 and ARM64. To check your current platform, use the uv version pinned in [Checks](../.github/workflows/checks.yml).

```bash
uv audit --locked
uv audit --locked --script packages/nninteractive/src/monailabel/nninteractive/worker.py
```

These checks cover known advisories and adverse project statuses for the resolved Python packages. Review native viewer downloads, container images and the actual packages in each deployment separately.

Fixture tests verify software behavior, not model accuracy. Tests below use scripted or local models unless an endpoint is explicitly configured.

## Try the project agents

Use a separate project with public Spleen CT scans, one Spleen label and no imported annotations. Sign in as a manager. The [agent guide](agents.md) lists the prerequisites for each action.

1. Open **Overview → Rank cases** and choose **Representative + diverse**. Check the eligible groups and confirm the preview shows zero predictions. Rank two cases. In **My Work**, verify that rank 1 is marked **Start here**. Expand **Why this order?** and check that only the second case has a diversity value.
2. Choose **Generate masks** with local VISTA3D. Confirm two predictions. Check **Generated masks** for two cases and any flags. Select one case, cancel **Send to pending review** and verify that neither case was submitted. Repeat and confirm. Check that **My Work → Pending review** and **Reviews** both show the selected case.
3. Open the other case in Slicer or OHIF. Verify that its mask loads automatically. Correct one slice and wait for the save. In **My Work**, verify that the case appears once and cannot be sent using the checkbox. Choose **More options → Suggest edits on nearby slices**. If there are suggestions, apply one, undo it and restore the edits in the viewer.
4. Submit in the viewer. Run **Second read** with a different compatible model and inspect the disagreement. The review decision stays pending until a reviewer records it.
5. Review the submission. For a **Good** decision, **Check release** should include that case and exclude unsubmitted cases. Download the reviewed ZIP and [verify it offline](agents.md#verify-a-download-offline).
6. Add a training setup and open **Learning advisor**. Check the group counts and any blockers. After training and evaluation, check that the latest version and per-structure changes match the comparison.

To test discovery, connect a test DICOMweb archive and select **Suggest series**. Check the patient and exclusion counts. The number of imported samples should change only after confirming the import.

## Workspace browser

```bash
uv sync --locked --group e2e
uv run --group e2e playwright install chromium
uv run --group e2e pytest --browser-e2e -m browser_e2e tests/e2e
```

To include local nnInteractive refinement and run GPU training, continuation and source-grid prediction checks for nnU-Net and TotalSegmentator CT/MRI, use these opt-in tests.

```bash
MONAILABEL_TEST_NNINTERACTIVE_GPU=1 uv run --group e2e pytest --browser-e2e tests/e2e/test_viewer_workflows.py
MONAILABEL_TEST_NNUNET_GPU=1 uv run pytest tests/test_nnunet.py
MONAILABEL_TEST_TOTALSEG_GPU=1 uv run pytest tests/test_totalsegmentator.py
```

Use `playwright install --with-deps chromium` if system libraries are missing. OHIF builds on first use; `MONAILABEL_OHIF_DIST` can reuse a current build. Annotation responses are fixtures; no hosted inference is called.

The viewer workflow checks use disposable synthetic cases and two accounts for independent readings. They exercise mask generation with an annotator account, selected submission, edit recovery, per-structure checks, correction suggestions and undo, help pins, NIfTI and PNG submissions and consensus review. Provider tests use a simulated worker to verify session reuse, cuboid bounds and cancellation. The [viewer guide](viewers.md#interactive-segmentation) describes local model requirements.

The workspace retries a failed read once after a network error. Browser checks interrupt the connection during account setup and dataset refresh to verify that the workspace retries only the dataset read.

The synthetic workspace tests exercise case assignment, mask flags, review handoff, random ranking, readiness and comparison previews. The volume viewer tests check source-grid draft recovery and cleanup after submission. With the current native integrations installed, run `tests/slicer/segmentation_edits.py` inside Slicer and `QuPath script tests/qupath/draft_guard.groovy` to check native draft handling.

## Browser desktops

Requires Linux and a running Docker daemon:

```bash
uv run --group e2e pytest --desktop-e2e -m desktop_e2e tests/e2e
```

These checks launch Slicer and QuPath in disposable containers. They verify that opening a generated mask loads the predicted voxels in Slicer or editable objects in QuPath while the case remains unsubmitted. They also cover source geometry, editing, submission, session lifecycle, clipboard, dictation insertion and resizing. Artifacts stay under `test-results/`.

OHIF and desktop voice checks inject speech-service events to verify transcript handling, permissions errors and draft preservation over HTTPS. Set `MONAILABEL_E2E_BROWSER_CHANNEL=msedge` to run these checks with an installed Microsoft Edge. They do not verify a physical microphone or the browser's transcription service.

Set `MONAILABEL_E2E_HOST` to an actual local IPv4 address for LAN checks. `MONAILABEL_E2E_LAN_ONLY=1` additionally tests an interface-only listener after local administrator setup. Physical tablets, speech recognition and display performance require device checks.

## Golden prompts

```bash
uv run python examples/render_golden_prompts.py --check
uv run python examples/verify_spleen_workflow.py --output /tmp/spleen-fixture.json
uv run python examples/verify_golden_stories.py --story both --output /tmp/golden-stories.json
```

These use temporary workspaces and deterministic fixtures. `--workspace /path/to/empty-directory` retains results; `--prompts /path/to/definition.json` selects another prompt set.

To test a local conversation model:

```bash
uv run python examples/verify_spleen_workflow.py --coordinator 4b --output /tmp/spleen-4b.json
uv run python examples/verify_golden_stories.py --coordinator lightning --story both --output /tmp/lightning-stories.json
uv run python examples/evaluate_coordinators.py --variant 4b --suite agents --output /tmp/4b-agents.json
uv run python examples/evaluate_coordinators.py --variant 4b --suite viewer-edits --output /tmp/4b-edits.json
uv run python examples/evaluate_coordinators.py --variant 9b --suite quickstart --output /tmp/9b-quickstart.json
```

`evaluate_coordinators.py` tests tool selection against fixture workspace metadata without executing operational tools. `--suite agents` checks all seven [project previews](agents.md#open-a-preview-from-chat). Use `--gpu` to match the local coordinator device. `--suite quickstart` checks every [quickstart prompt](prompts.md). `--variant` accepts `4b`, `9b` or `lightning`. Use `--case` to select a prompt (repeat for several), or `--story` to select a golden story. `--provider openai --model gpt-6-astra` tests the hosted assistant using `OPENAI_API_KEY` and incurs API charges. Full training budgets and hosted annotation quality require separate runs.

For real Decathlon/VISTA3D execution with an existing coordinator:

```bash
uv run python examples/verify_spleen_workflow.py --real \
  --coordinator-url http://127.0.0.1:8001/v1 \
  --coordinator-model YOUR_SERVED_MODEL \
  --cache-dir workspace/.cache/datasets \
  --output /tmp/spleen-real.json
```

This downloads data/weights, annotates cases, fine-tunes a derived model and compares it with the base against held-out references. `MONAILABEL_MODELS_DIR` selects the model cache. Evaluation imports accept supplied references automatically; generated annotations still need review.

## Native viewers

Check orientation, selected-slice scope, colors, editable hints, stale-revision rejection and corrected review with asymmetric disposable images. Preserve user drafts.

Model execution checks:

```bash
uv run python examples/check_gpu.py
uv run python examples/vista3d_smoke.py
uv run python examples/sam2_smoke.py --frames 70
```

The model checks download missing weights and reuse local copies. SAM checks propagation across its 64-frame chunk boundary. Neither requires a second coordinator. Run on the target hardware; see [DGX Spark](spark.md).

## Video and CVAT browser tests

The manual **Video and CVAT E2E** workflow requires a self-hosted Linux runner labeled `nvidia` with Docker and the system prerequisites installed. It uses a disposable workspace.

Requires Docker Compose, FFmpeg/ffprobe and Chromium:

```bash
uv run --locked --group e2e pytest tests/e2e --video-e2e -m video_e2e -v -s --junitxml=test-results/video-e2e.xml
```

Tests use separate services, ports and workspaces; teardown removes their containers and volumes. First runs download CVAT images and, for tracking checks, public samples and SAM weights. Screenshots and redacted logs stay in `test-results/video-*`.

The suite covers native editing, draft preservation, tracking, submission/review, revision conflicts and restart persistence. The [CI workflow](../.github/workflows/video-e2e.yml) uploads its artifacts. Ordinary `uv run pytest` skips opt-in browser suites.

To include an existing coordinator in the snare test:

| Environment variable | Value |
| --- | --- |
| `MONAILABEL_E2E_COORDINATOR_URL` | Compatible API base URL |
| `MONAILABEL_E2E_COORDINATOR_MODEL` | Served model name |
| `MONAILABEL_E2E_COORDINATOR_KEY_ENV` | Optional environment variable holding its key |
| `MONAILABEL_E2E_COORDINATOR_TIMEOUT` | Request timeout; default 240 seconds |
| `MONAILABEL_E2E_COORDINATOR_MAX_TOKENS` | Output budget; default 8,192, use 4,096 for managed Nano 4B |

Annotation remains a fixture; CVAT, frame extraction and SAM execute normally.

## Scoped review and local learning

The scoped browser suite accepts one region/range, requests changes to another, and checks that U-Net training uses only accepted coverage. Native QuPath and CVAT tests also apply the resulting checkpoint in the viewer. Run with `--browser-e2e`, `--desktop-e2e` or `--video-e2e` as appropriate.

For release artifacts, run [pip checks](releasing.md#prepare-a-release) and [Docker checks](docker.md#verify-a-build).
