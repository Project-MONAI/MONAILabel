# Package boundaries and runtime

See [system architecture](design.md) for deployment, data flow and review decisions.

## Packages

Each `packages/` directory is a uv workspace project with its own dependencies. The root owns the shared lockfile and development tools. Releases bundle these projects into the single `monailabel` distribution.

| Package | Responsibility |
| --- | --- |
| `monailabel` | Launcher and public release metadata |
| `core` | Domain records, geometry, provider/trainer interfaces |
| `providers` | Local Gaussian baseline, hosted model catalogs, annotation and conversation adapters |
| `monai` | U-Net, nnU-Net v2 and VISTA3D inference/training |
| `totalsegmentator` | CT/MRI inference and fine-tuning in isolated workers |
| `sam` | SAM 2.1 and MedSAM2 adapters |
| `nninteractive` | Prompted CT/MRI inference in a pinned worker environment |
| `sam-runtime` | Pinned upstream SAM inference source |
| `dicom` | DICOMweb import, decoding, viewing conversion and reviewed SEG encoding |
| `viewers` | Slicer, QuPath, OHIF and CVAT provisioning/adapters |
| `server` | Services, storage, jobs, authentication, API and web console |
| `client` | HTTP client, CLI and synthetic demo |

`core` has no HTTP, storage or vendor dependencies. Providers and clients must not import server code. Python packages share the `monailabel` namespace without a common `__init__.py`; the SAM runtime uses upstream `sam2` and `efficient_track_anything` namespaces.

Within `server`, feature services own lifecycle and revision rules. Routes handle authentication and transport. `models/api.py` groups model registration, provider selection and defaults. `learning_api.py` groups training, evaluation, promotion and active learning. `models/service.py` validates the project version and active model in the same transaction as each default change. `assistant_tools/` adapts typed actions to those services. Keep viewer provisioning in `viewers`, catalog discovery in `providers/catalog/`, and DICOM decoding in `dicom`. Providers never access workspace storage.

## Project agents

The web dashboard and the coordinator's typed `plan_agent` tool open the same forms. The tool is available only in a project workspace. Chat requests to change saved reviews return a `review_preview` with a `BatchReviewRequest`. The user confirms the visible revisions before the client sends that request to the existing review decisions endpoint. `agent_api` checks project scope and permissions. `selection_pool` derives eligibility using connected source groups and reservations. `acquisition` scores features, masks and regional uncertainty. `selection` binds a preview to the request, eligible revisions, model versions and observed correction history. Jobs recheck the plan at submission. Assignments recheck the returned cases and eligibility. The optional `EntropyProvider` port keeps probability computation in the model runtime.

`batch_annotation` checks completed model outputs against the current case, project, assignment and draft revisions. The dashboard shows each generated mask together with its saved edits. Direct submission reuses the selected immutable masks in one transaction. A changed selection cancels the whole submission. Review decisions remain separate.

`correction_preview` reads the authenticated user's current draft. Applying or undoing a preview uses the same version-checked draft write as the viewer. `dataset_release` checks current references and produces a release fingerprint. `dataset_exports` repeats that check when capturing the immutable export inputs.

The standalone `client.verify` module reads downloaded archives and issues aggregate findings without a server session or filesystem extraction. The verifier checks declared geometry and referenced files. Source pixel inspection remains a viewer task.

## Data and learning

- Images use `H×W×C` or `I×J×K×1` arrays. Saved masks use uint8 project class IDs on the source grid, in C-order. Training masks use signed integers; `-1` excludes unreviewed pixels.
- Proposals record geometry, model and base revision. Applying or submitting checks that revision and any intervening viewer draft changes.
- Slice inference restores source orientation before merging. Region inference updates only its crop. Failed or cancelled multi-part inference publishes no partial proposal.
- A project assignment links a source and task to a membership. Batch changes check each observed assignment ID. The web workspace derives ready tasks from the current review records, including independent regions and video ranges.
- 3D Slicer, OHIF, QuPath and CVAT provide editing. The workspace manages viewer launches, inspection forms and review. `core.inspection` defines the contracts. `server.inspection_api` accepts source-grid masks, private draft versions and viewer exports. `server.mask_operations` returns findings or non-mutating previews. `server.inspection` checks per-target confirmation against submitted pixels and excludes uncertain labels from approved coverage.
- Independent readings are separate records. Both must exist before a reviewer can reconcile them into a pending revision. Pins retain source coordinates and a revision, including zero-based video frames. Server revision checks remain authoritative.
- Correction records link a viewer submission to its inspected proposal targets when the viewer supplies a proposal ID. A reviewer correction can retain the original baseline. Aggregation requires a current accepted revision and excludes connected patient and image groups held out for any model or evaluation set.
- The volume viewers save compressed, owner-scoped drafts in SQLite with a compare-and-swap version and base revision. Source deletion and draft replacement reclaim the associated blob. QuPath uses its native project on the viewer machine.
- Annotation revisions and review decisions are immutable. Corrected acceptance saves the revision and decision atomically. Region and video-range revisions retain independent review decisions.
- Each model owns a stable patient/slide/procedure split over shared datasets. Snapshots freeze image, annotation and review revisions. Evaluation-only groups are excluded from every model's training.
- Evaluation requires accepted references and rejects known training overlap. Training preserves base weights and publishes derived versions with lineage; model promotion is explicit.

Readiness shares the training run planner, sample filters and grouping rules. The comparison preview and job share reference selection and check both models for training overlap. Preview mode keeps evaluation references, splits and snapshots in memory. Mask checks read immutable annotations. Model comparisons accumulate per-source foreground counts and matched mask previews during the existing candidate and baseline passes.

The optional `Project.structure_guide` stores notes by foreground ID. A project edit checks the base version. Removing an unused structure retires its note with its ID. The guide supplies viewer instructions and stays outside model label definitions.

Video records retain original files and presentation timestamps. The timeline in `review_units.video` reads the frozen document for the requested revision, clips transitions to the review scope and returns up to 100 events. Tracks use zero-based source frames and pixel-edge coordinates. CVAT drafts, submitted tracks and lossless proposal masks are stored separately. Accepted polygon ranges provide segmentation samples; unreviewed pixels are excluded from loss. See [video contracts](video.md#api-and-data-retention) and [learning rules](workflows.md#train-a-model).

## Services and storage

One server process owns a workspace lock. SQLite transactions publish related records atomically; arrays, files and checkpoints are content-addressed. Background jobs support cooperative cancellation. Restart marks unfinished jobs interrupted. Idempotency keys require matching project, operation and payload.

The default workspace is `workspace/`, with downloads under `.cache/`. Credentials are encrypted using `secrets.key`. Back it up with the database. Passwords use salted scrypt and stored session tokens are hashed. Disabling an account revokes its sessions. Removing a project membership leaves its annotations and review history intact. See [Securing a workspace](security.md) for role boundaries, deployment and recovery.

Sample deletion removes associated annotations, proposals, reviews, activity records and empty unpublished evaluation imports in one transaction. Dataset-declared structure names are retained on samples so deletion can also remove structures and defaults that no surviving sample, annotation, model or editor uses. Deleting the last sample clears leftover unused project structures, including definitions from older imports. Remaining label IDs stay unchanged and removed IDs are never reassigned to another structure. Deletion still checks active jobs and saved learning/reference dependencies. Project deletion retains shared caches and external viewer data. Unreferenced artifacts are collected before workers start.

The nnInteractive package runs a single reusable refinement worker per server. Its key includes project, asset, revision, model, account and viewer session. Each request replays the current binary seed and all signed hints on the cached source. Key changes, failure, cancellation, two minutes of inactivity or service shutdown release the worker. Volume boxes use a central planar prompt and a provider-side output constraint. Ordinary point and box inference still supports single-use workers.

## API and clients

The running server exposes `/docs` and `/openapi.json`. Browser cookies and bearer tokens use the same project authorization. UI and assistant tools call the same services. The coordinator has no shell or arbitrary-code tool.

Slicer and QuPath run locally or in account-owned browser desktops. The `viewers` package owns provisioning and display processes. The `server` package owns sessions, credentials and authenticated display transport. OHIF and CVAT run in the browser. Viewer adapters preserve native geometry and drafts; backend providers execute models.

Interactive models declare supported input types and output scopes. Slicer, OHIF, QuPath and CVAT build their controls from those capabilities and retain hints per image and target; video inputs also belong to an object and frame. Typed assistant actions start, stop or edit hints. Viewer annotation skills are filtered by the source's image, volume or video kind. Update calls the inference service directly, with the same revision and draft checks as assistant-triggered inference.

See [provider contracts](providers.md), [viewer setup](viewers.md), [release checks](releasing.md) and [development checks](../AGENTS.md#development).
