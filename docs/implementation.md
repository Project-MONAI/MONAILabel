# Architecture and package boundaries

MONAI Label turns medical images and video into reviewed datasets. Teams can use the same references to train models, compare versions and prepare a local release.

## System boundaries

One server process owns a workspace. The browser, viewer extensions and Python client share its API. The server checks project access and revisions before writing changes.

```mermaid
flowchart TB
    web["Web workspace<br/>Projects, My Work, reviews, learning"]
    viewers["Viewer integrations<br/>3D Slicer, OHIF, QuPath, CVAT"]
    client["Python client and CLI"]
    subgraph server[" "]
      api["MONAI Label API<br/>Authentication and project roles"]
      chat["Assistant<br/>Typed tools"]
      services["Project services<br/>Agents, annotations, decisions and snapshots"]
      jobs["Job workers<br/>Progress, cancellation and results"]
      api --> services
      api --> chat --> services
      services --> jobs
    end
    web --> api
    viewers --> api
    client --> api
    services --> records[("SQLite<br/>Revisions, decisions and private mask drafts")]
    jobs --> files[("Artifact storage<br/>Sources, masks, exports and checkpoints")]
    jobs --> models["Local model runtimes<br/>Inference and training"]
    jobs -.-> remote["Optional hosted inference"]
    jobs -.-> archive["DICOMweb and sample downloads"]
```

The assistant translates requests into typed actions. Direct controls call the same services. A configured conversation model can receive messages and workspace context. A separately selected annotation provider can receive image data. [Security and data handling](security.md) covers both paths.

## Deployment

| Component | Where it runs | What it owns |
| --- | --- | --- |
| Workspace | Browser | Navigation, task lists, previews and job controls |
| Slicer and QuPath | Native desktop on localhost or an account-specific server desktop | Volume and pathology editing |
| OHIF | Browser with the MONAI Label extension | Volume inspection and segmentation |
| Managed CVAT | Browser with a separate Docker Compose service | Video tracks and saved CVAT drafts |
| Server | Linux host | Project membership, data, job queue and review history |
| Model adapters | Local processes or configured endpoints | Predictions, training and checkpoint handling |

External CVAT uses its own sign-in. A browser desktop streams the native application. Large volume and model jobs run on the host or the selected provider.

## Packages

Each `packages/` directory is a uv workspace project with its own dependencies. The root owns the shared lockfile and development tools. Releases bundle these projects into the single `monailabel` distribution.

| Package | Responsibility |
| --- | --- |
| `monailabel` | Launcher and public release metadata |
| `core` | Domain records, geometry, provider/trainer interfaces and the GPU rule for local models |
| `providers` | Local Gaussian baseline, hosted model catalogs, annotation and conversation adapters, the training recipe registry and the [training worker](#training-workers) |
| `monai` | U-Net, nnU-Net v2 and VISTA3D inference/training |
| `totalsegmentator` | CT/MRI inference and fine-tuning in isolated workers |
| `sam` | SAM 2.1 and MedSAM2 adapters and prompted fine-tuning |
| `nninteractive` | Prompted CT/MRI inference in a pinned worker environment |
| `sam-runtime` | Pinned upstream SAM inference source |
| `dicom` | DICOMweb import, decoding, viewing conversion and reviewed SEG encoding |
| `viewers` | Slicer, QuPath, OHIF and CVAT provisioning/adapters |
| `server` | Services, storage, jobs, authentication, API and web console |
| `client` | HTTP client and CLI |

`core` has no HTTP, storage or vendor dependencies. Providers and clients must not import server code. Python packages share the `monailabel` namespace without a common `__init__.py`; the SAM runtime uses upstream `sam2` and `efficient_track_anything` namespaces.

A message that counts things names one of them in the singular: use `counted` from `core.text` in Python and from `static/ui.js` in the web console.

Within `server`, feature services own lifecycle and revision rules. Routes handle authentication and transport. `models/api.py` groups model registration, provider selection and defaults. `learning_api.py` groups training, evaluation, promotion and active learning. `models/service.py` validates the project version and active model in the same transaction as each default change. `assistant_tools/` adapts typed actions to those services. `sso.py` runs the optional OpenID Connect sign-in and `jose.py` verifies its ID tokens; accounts, sessions and project roles stay in `auth.py`. Keep viewer provisioning in `viewers`, catalog discovery in `providers/catalog/`, and DICOM decoding in `dicom`. Providers never access workspace storage.

## Annotation and review

```mermaid
sequenceDiagram
    actor A as Annotator
    participant V as Viewer
    participant S as Server
    participant M as Model
    actor R as Reviewer
    A->>V: Open sample and annotation guide
    V->>S: Load source and current revision
    opt AI assistance
        V->>S: Request a prediction on a target
        S->>M: Run on the selected image or region
        M-->>S: Return a proposed mask or track
        S-->>V: Return the proposal and base revision
    end
    A->>V: Inspect and edit the draft
    V->>S: Submit against the base revision
    S->>S: Check access, geometry and revision
    S-->>R: Queue an immutable revision for review
    R->>S: Accept or request changes
```

A stale submission requires the user to reopen the current revision. Saved drafts remain recoverable. Whole scans, pathology regions and video ranges have distinct review scopes. A change to one region or range preserves decisions on unaffected units.

| State | Effect |
| --- | --- |
| Proposal | A model result awaits inspection. It has no review decision. |
| Draft | The annotator can continue editing. Slicer and OHIF share private volume drafts. QuPath and CVAT retain native drafts. |
| Submitted | Reviewers inspect the exact revision, label coverage and any quality flags. |
| Needs changes | A correction creates a new revision for review. |
| Accepted | The reviewed scope can enter an eligible snapshot or reviewed release. |

Viewer decisions (`/annotations/{id}/decision`, `/assets/{id}/review-complete`, `/videos/{id}/decision`) carry `decision_id`, the latest decision the reviewer saw, or `null` for none. A stale value is rejected. A request without it cannot accept over another reviewer's Needs changes.

## Project agents

The web dashboard and the coordinator's typed `plan_agent` tool open the same forms. The tool is available only in a project workspace. Chat requests to change saved reviews return a `review_preview` with a `BatchReviewRequest`. The user confirms the visible revisions before the client sends that request to the existing review decisions endpoint. `agent_api` checks project scope and permissions. `selection_pool` derives eligibility using connected source groups and reservations. `acquisition` scores features, masks and regional uncertainty. `selection` binds a preview to the request, eligible revisions, model versions and observed correction history. Jobs recheck the plan at submission. A finished ranking or second read keeps its results when other project work changed meanwhile. It leaves out cases that are no longer eligible and fails only if its models or targets changed. Assignments recheck the returned cases and eligibility. The optional `EntropyProvider` port keeps probability computation in the model runtime.

`batch_annotation` checks completed model outputs against the current case, project, assignment and draft revisions. Chat batches skip cases that have a private draft or are assigned to another annotator. The dashboard shows each generated mask together with its saved edits. Direct submission reuses the selected immutable masks in one transaction. A changed selection cancels the whole submission. Review decisions remain separate.

`correction_preview` reads the authenticated user's current draft. Applying or undoing a preview uses the same version-checked draft write as the viewer. `dataset_release` checks current references and produces a release fingerprint. `dataset_exports` repeats that check when capturing the immutable export inputs.

`label_agent` is [New label](agents.md#take-a-label-from-first-annotations-to-a-local-model): one label of a volume project, from its first masks to a trained local model and its score on held-out cases. It reads the project's defaults to find the specialist that annotates the label and never writes them. It stores one `LabelWork` per label, and that record holds only settings: the override, the thresholds, the recipe, the check settings, and three settings that each keep the manager who turned them on and when: auto-accept, going on by itself (`continues`) and the standing approval to send images (`sends`, with the hosts it names). The step a label is at is never stored. Every request reads the project's samples, proposals, annotations, decisions, jobs, the label's training setup with its split, its versions, their scores and the project's defaults, and derives the route, the counts and the step from them, so a step cannot drift from the records. Under `/api/projects/{project_id}/labels/{label_id}/agent`, `GET` returns that status, `POST /preview` a plan with a fingerprint, `POST /run` does a step whose fingerprint and project version match, `PUT /settings` saves settings against their version, `GET /record` returns what the label cost and produced, and `GET /cases` returns a `LabelCase` for every volume of the project: its place in the label's training, its state, the models its mask of the label came from and the member it is with. All of them are a manager's. `GET /api/projects/{project_id}/label-agents` returns a `LabelProgress` for every started label of a project, for any member: the state, one sentence, why it stopped, the work under way with its progress, what waits for people, the round with its steps as `PathStep`s, and how many cases the label has and how many are accepted. The coordinator's `plan_agent` tool with `task="label"` reads the same status and opens the dialog; it does not preview or run a step.

Under the same label agent path, managers can call `POST /stop`, `POST /resume` and `DELETE` with the training setup ID (`learner_id`) and settings revision (`base_version`). Stop and delete cancel only jobs owned by the run in the same transaction as the settings update. Job submission checks the revision again when it queues the job. Stop sets `paused` and retains the automatic or manual mode for resume. Delete clears the course and resets settings with a newer revision. The training setup and its split remain available, and a `LabelModelFloor` keeps the per-case promotion threshold for its versions. The `batch_size` setting controls first annotations and round estimates. A manual step can override it with `limit`. A Start request can include a versioned `start_settings` update. The preview validates these choices without writing them and returns the effective values in `LabelPreview.start` for the dialog. The fingerprint covers the saved revision and the requested changes. Start commits the confirmed settings in the same transaction as the split and the link to the training setup.

A step reuses the service that owns its work. The start creates a `Learner` and writes every patient group's place into its `ModelSplit`, by the order a training run would use, so that held-out cases are known before any is annotated. First annotations are `batch_annotation` runs planned by `selection`, with `AgentRequest.first` where a hosted vision model helps. The check is a `mask_checks` job for the label's pending proposals that no finished check has looked at. Training is `learning.start`. Where a specialist supports the label the comparison is an `Evaluation` against it; otherwise it is a job of kind `label_compare` that scores the version on accepted held-out cases, measures how close the stored first annotations of those cases were, and stores a `LabelComparison`. What the run asks of a local model is read from the latest of these and stated in the status; nothing is written from it. `evaluation_reading` makes the same reading of any stored `Evaluation` for the Models page, for both of its models and with the same `began_as`: `GET /api/projects/{project_id}/evaluation-readings` returns an `EvaluationReading` for each evaluation, and the evaluation is left as it was stored. A `Promotion` that an earlier release recorded for a label, with the `evaluation_id` or `comparison_id` it rests on, is returned by `GET /record` as what happened.

`label_course` is New label going on by itself. `Continuation` is a thread owned by `Services` that the CLI launcher starts (`create_app(continue_labels=True)`); an app made without it, as in tests, runs none, and tests call `advance` or `tick` themselves. A tick visits each active, unpaused `LabelWork` with `continues` on, skips a label while the job it started is not finished and while the project's change counter has not moved since its last look, and survives whatever a look raises. `advance` reads the status as the manager the label goes on under, takes the step that `turn` names, and runs it through `plan` and `run` with the plan's own fingerprint and project version, exactly as a confirmation does. `turn` is a pure function of the status: it walks the steps in the order they are proposed, leaves the check out without a standing approval, and returns a state (`working`, `review`, `manager`, `stopped`, `done`) with its sentence. What keeps it from looping is a `LabelCourse` record per label, apart from the settings: for each step the last time New label took it, with the job it started and a key of what the step took (its cases, model and versions). A step whose job failed or was cancelled, or whose key is unchanged since it last ran, is held until a manager's own `run` of that step clears the entry; an interrupted job is started once more. The record also keeps the list of steps taken, which `GET /record` returns as `taken`. The steps that are held as the label stands, each with why, are returned beside them as `held`. A step that sends images is taken only when `approves` finds every destination of its plan among the hosts of the standing approval.

In the web workspace `static/agent-page.js` holds the list of a project's agents, which Overview shows in short, and the [Agents page](agents.md#the-agents-page): it reads the address, decides whether the list, an agent, a run of New label or one job is open, and reads what that screen needs. `static/agent-parts.js` is what the screens share: the stages, the words and colours of a state, the row of a run and the tables of runs. `static/agent-run.js` draws a run of New label with its parts, `static/agent-kind.js` an agent and the ranking of Case selection, and `static/agent-job.js` one job. Overview draws its running rows with the same functions, so a run reads the same in both places. For a run of New label the page reads the label's status and record, as a manager may, the cases while the Cases part is open, and the latest lines of `GET /api/jobs/{job_id}/logs` for the work under way; for a job it reads those log lines alone. It reads them again with every refresh of the page. A `Job` keeps `finished_at`, `started_by` (the account that asked, by name) and `label_run` (the label whose run started the job automatically or by manager confirmation), which is what the rows and tables of runs show. The switch **Go on by itself** is the view function of `static/label-agent.js` that the dialog uses too, so the two never differ.

Auto-accept has one way in: the `settled` callback that `mask_checks.start` receives only when New label starts a check with the setting on. For each finished case the callback reads the label again inside one write, and `auto_accept_refusal` gives the reason a person must decide or none. Whatever is not plainly a pass counts against the case. An accepted case gets a submitted revision, a `ReviewDecision` whose `reviewer_id` is the reserved `new-label`, which is no account's id and cannot sign in, and an `AutoAcceptance` that keeps the manager, the time the setting was turned on, the settings version, the check job, the model and the slices. The check's job stores, for every case, whether it was accepted or why not.

`hosted_use` counts the images that leave for hosted models. `Models` wraps the hosted segmenters, classifiers, mask reviewers and locators it hands out, and `regions` and `video.tracking`, which hold their own providers, count before each request. A `HostedUse` row is keyed by project, labels, purpose, job kind, model and receiving host, and holds the number of images and requests and the time of the last one. It names no case, job or person. It is written before the request leaves, so a failed request stays counted, and a request whose count cannot be written is not sent. The rows are no part of the project's working records: deleting samples or jobs keeps them, and deleting the project removes them. A `LabelWork` goes with its label, and an `AutoAcceptance` with its sample.

The standalone `client.verify` module reads downloaded archives and issues aggregate findings without a server session or filesystem extraction. The verifier checks declared geometry and referenced files. Source pixel inspection remains a viewer task.

## Data and learning

```mermaid
flowchart TB
    accepted["Accepted references"] --> split["Group by patient, slide or procedure"]
    split --> train["Model-specific training split"]
    split --> held["Held-out validation groups"]
    reserved["Independent evaluation set"] --> compare["Compare on the same references"]
    train --> snap["Immutable training snapshot"]
    snap --> derived["Derived checkpoint"]
    base["Base checkpoint"] --> derived
    held --> compare
    derived --> compare
    compare --> decision["People choose which model to use"]
    accepted --> gate["Check release and exclude reserved groups"]
    gate --> zip["Reviewed ZIP and offline verification"]
```

- Images use `H×W×C` or `I×J×K×1` arrays. Saved masks use uint8 project class IDs on the source grid, in C-order. Training masks use signed integers; `-1` excludes unreviewed pixels.
- A whole slide has no array. The uploaded file is stored once, as sent, and the sample records its pyramid levels and pixel size. `server.slides` reads the TIFF layout itself with fixed limits on directories, fields, tiles and offsets, bounds each tile's stored and decoded size before or while decoding, and keeps at most eight slides open. `GET /api/assets/{id}/slide/region` returns a rectangle of one level as a JPEG display tile of at most 2048 by 2048 pixels, never cached. A route keyed by an image acts on a slide only when it is listed in `access.SLIDE_ROUTES`; the others, and services that need a whole-image array or mask, refuse with `slide_region_required`.
- Region work on a slide never builds an array of the slide's size. `slides.regions` reads the full-resolution pixels of the requested rectangle from the stored file, at most 16,777,216 of them, for annotation; review previews, training and scoring read them the same way through `Sample.slide`. A proposal and every saved revision of a slide region hold a mask of the region's own size, with the region's origin in full-resolution coordinates. `POST /api/assets/{id}/slide/region-submissions` saves one region against that region's own revision and refuses a region that overlaps another; `GET /api/review-units/{id}/region-mask` returns a region's label map for its own pixels. `POST /api/review-units/{id}/review-complete` accepts a region as its reviewer corrected it: a label map that differs from the reviewed revision becomes the region's next revision, which names the revision it corrects, and Good is recorded on the revision that results. A slide has no whole-image annotation: its revision counts region submissions, and its regions are review units like those of an ordinary image.
- An area of a slide larger than one region is annotated by `POST /api/assets/{id}/slide/area-annotations`, a job of kind `annotate_area` that whoever may annotate the project may cancel. `core.slide_areas` divides the area into regions of at most 4,096 pixels per side whose borders lie on tile borders, and refuses more than 4,096 tiles or 268,435,456 pixels. Each tile is read from the stored file at full resolution with its context, also across a border between two regions, and the model's answer is kept only for the pixels that no other tile writes. One tile of pixels and one region's label map are in memory at a time. The job stores one proposal per region when it ends, none when it is cancelled or fails, and submits nothing. Before any tile is read it refuses an area that overlaps a submitted region, a model that needs prompts or reads volumes, and a remote model unless the request sets `allow_remote`; that refusal has status 428 and code `remote_confirmation_required`.
- Proposals record geometry, model and base revision. Applying or submitting checks that revision and any intervening viewer draft changes.
- Slice inference restores source orientation before merging. Region inference updates only its crop. Failed or cancelled multi-part inference publishes no partial proposal.
- A project assignment links a source and task to a membership. Batch changes check each observed assignment ID. The web workspace derives ready tasks from the current review records, including independent regions and video ranges.
- 3D Slicer, OHIF, QuPath and CVAT provide editing. The workspace manages viewer launches, inspection forms and review. `core.inspection` defines the contracts. `server.inspection_api` accepts source-grid masks, private draft versions and viewer exports. `server.mask_operations` returns findings or non-mutating previews. `server.inspection` checks per-target confirmation against submitted pixels and excludes uncertain labels from approved coverage.
- Independent readings are separate records. Both must exist before a reviewer can reconcile them into a pending revision. Pins retain source coordinates and a revision, including zero-based video frames. Server revision checks remain authoritative.
- Correction records link a viewer submission to its inspected proposal targets when the viewer supplies a proposal ID. A reviewer correction can retain the original baseline. A record also holds the seconds the person was active on the sample and the number of edits, as the viewer measured them: `inspections`, `review-mask`, `review-complete` and `review` each take `active_seconds` and `edits`, and a client that measures neither sends none. A whole-image submission that states time or edits without a proposal, a coverage answer or a reviewer's correction, such as a mask drawn from nothing, leaves a record that names no proposal and no model; case ranking by cost leaves such records out. Aggregation requires a current accepted revision and excludes connected patient and image groups held out for any model or evaluation set.
- The volume viewers save compressed, owner-scoped drafts in SQLite with a compare-and-swap version and base revision. A draft also keeps the seconds, the edits and the standing proposal that its viewer stated with its last save; a proposal that is not pending for that sample and revision is left out and the mask is saved all the same. Source deletion and draft replacement reclaim the associated blob. QuPath uses its native project on the viewer machine.
- Annotation revisions and review decisions are immutable. Corrected acceptance saves the revision and decision atomically.
- A revision of a 2D image can hold cell types, an optional list on `Annotation` and on the `UnitAnnotation` of a region of an ordinary image. Each names one object by a pixel of it, so the label map stays the only record of where objects are; `cell_types.resolve` refuses a list whose pixel is not on its label or that gives one object two types, and stores one entry per object. QuPath sends the list as a `cell_types` part beside the `mask` part of `review-mask`, `review-complete` and `inspections`, or in the metadata of `region-submissions`. A request without a list keeps the types of the objects that are still there; an empty list removes them. A changed type is a new revision even when no pixel changed. Samples, snapshots, training and evaluation have no field for cell types.
- Each model owns a stable patient/slide/procedure split over shared datasets. New cases from a known group follow that group. Snapshots freeze image, annotation and review revisions. Evaluation-only groups are excluded from every model's training.
- Evaluation requires accepted references and rejects known training overlap. An explicit training override can allow unreviewed labels and records who authorized it. Training preserves base weights and records the parent, configuration and snapshot of each derived version; model promotion is explicit.
- A fine-tuned SAM 2.1 or MedSAM2 version is a `sam-delta-v1` artifact: the trained mask-decoder and prompt-encoder tensors, the optimizer state, and the repository, revision and SHA-256 of its base. The pinned base checkpoint is never written. A delta is read as tensors only and must match the trained names, shapes and types of that base, which is never used in its place. SAM models are scored under the `box-v1` prompt protocol recorded on training reports and evaluations.

Readiness shares the training run planner, sample filters and grouping rules. The comparison preview and job share reference selection and check both models for training overlap. Preview mode keeps evaluation references, splits and snapshots in memory. Mask checks read immutable annotations. Model comparisons accumulate per-source foreground counts and matched mask previews during the existing candidate and baseline passes.

The optional `Project.structure_guide` stores notes by foreground ID. A project edit checks the base version. Removing an unused label retires its note with its ID. The guide supplies viewer instructions and stays outside model label definitions.

Video records retain original files and presentation timestamps. The timeline in `review_units.video` reads the frozen document for the requested revision, clips transitions to the review scope and returns up to 100 events. Tracks use zero-based source frames and pixel-edge coordinates. CVAT drafts, submitted tracks and lossless proposal masks are stored separately. Accepted polygon ranges provide segmentation samples; unreviewed pixels are excluded from loss. See [video contracts](video.md#api-and-data-retention) and [learning rules](workflows.md#train-a-model).

## Services and storage

One server process owns a workspace lock. SQLite transactions publish related records atomically; arrays, files and checkpoints are content-addressed. Jobs support cooperative cancellation. Stopping the server interrupts running jobs and does not start queued ones. A request that cannot get the workspace database within its wait is answered with HTTP 503 and `Retry-After` and changes nothing. Restart marks unfinished jobs interrupted. Idempotency keys require matching project, operation and payload.

Jobs run in two lanes with separate workers. The interactive lane takes requests where a person waits on one sample: single-sample annotation and refinement, a model comparison started from a viewer, boxes and ROIs, object classification, video prompts and tracking, and opening a viewer or video editor. Every other job, such as training, evaluation, batch annotation, annotating an area of a whole slide in tiles, case selection, imports and exports, uses the background lane and never takes an interactive worker. `MONAILABEL_INTERACTIVE_JOBS` and `MONAILABEL_BACKGROUND_JOBS` set the number of workers in each lane; both default to 2. `MONAILABEL_INTERACTIVE_JOBS=0` removes the reserved lane, so every job shares the background workers. The server does not start with an invalid value. A long single-sample request, such as annotating every slice or tracking a long frame range, holds its interactive worker until it finishes.

The lanes do not add model capacity. Local U-Net and VISTA3D training and inference share one runtime and run one at a time, because they share the GPU and PyTorch's process-wide random and thread state. A request for one of these models still starts at once. While a training run holds the runtime, the request shows that as its progress message, and a queued training run logs it. The request runs when the runtime is free and stops waiting when its job is cancelled. SAM 2.1 and MedSAM2 requests, including video tracking, also run one at a time, and so do nnInteractive refinements. A request queued behind another one shows that as its progress message and stops waiting when its job is cancelled.

The default workspace is `workspace/`, with downloads under `.cache/`. Credentials are encrypted using `secrets.key`. Passwords use salted scrypt, stored session tokens are hashed and expired sessions are removed. See [Securing a workspace](security.md) for role boundaries, deployment and recovery.

Sample deletion removes a sample's records in one transaction; [Delete samples](datasets.md#delete-samples) lists them. Dataset-declared label names are retained on samples so deletion can also remove labels and defaults that no surviving sample, annotation, model or editor uses, including definitions from older imports. Remaining label IDs stay unchanged and removed IDs are never reassigned to another label. Deletion still checks active jobs and saved learning/reference dependencies. Project deletion retains shared caches and external viewer data. Snapshots, reference versions, model records, evaluations and training reports are removed only through their own dependency checks. Unreferenced artifacts and files left by interrupted writes or export builds are collected at every start, before workers run.

The nnInteractive package runs a single reusable refinement worker per server. Its key includes project, asset, revision, model, account and viewer session. Each request replays the current binary seed and all signed hints on the cached source, every connected mark as its own interaction with its own prediction. Key changes, failure, cancellation, two minutes of inactivity or service shutdown release the worker. Volume boxes use a central planar prompt and a provider-side output constraint. Ordinary point, box, scribble and lasso inference still supports single-use workers.

## Training workers

A [training worker](workflows.md#training-workers) is a `monailabel worker` process on another machine that takes training runs from the server. It uses the `core`, `providers`, `monai`, `totalsegmentator`, `sam` and `sam-runtime` packages and their dependencies (PyTorch, MONAI, nnU-Net, TotalSegmentator), and never starts or imports the `server` package. [Securing a workspace](security.md#training-workers) lists what the server accepts from a worker.

`providers.recipes` maps each recipe to its trainer and names the files its saved state refers to, so the server and the worker build the same trainers. `providers.worker` holds the protocol contracts, the HTTPS client and the command. `server.workers` holds the tokens, the queue and leases, the routes under `/api/workers` and the checks on returned files. Distribution sits behind the `Trainer` and `VolumeTrainer` interfaces: `Recipes.trainer` wraps the local trainer in one that queues the run when a connected worker can take it. nnU-Net checkpoints store their training history as plain numbers, so a checkpoint returned by a worker loads with PyTorch's restricted loader.

## API and clients

The running server exposes `/docs` (Swagger UI), `/redoc` and `/openapi.json` to signed-in users. Both pages use pinned upstream bundles under `static/vendor/`, recorded with their hashes and licenses in that folder's README. `server.network` applies `X-Forwarded-For` and `X-Forwarded-Proto` from [trusted proxies](security.md#reverse-proxies-and-https) before the host, origin and account checks read the client address and scheme, and the launcher turns off Uvicorn's own handling of those headers. Browser cookies and bearer tokens use the same project authorization. The coordinator has no shell or arbitrary-code tool.

Slicer and QuPath run locally or in account-owned browser desktops. The `viewers` package owns provisioning and display processes. The `server` package owns sessions, credentials and authenticated display transport; `server.desktops.relay` gives each desktop, which has no network, a private socket to this server's API. OHIF and CVAT run in the browser. Viewer adapters preserve native geometry and drafts; backend providers execute models.

Interactive models declare supported input types and output scopes. Slicer, OHIF, QuPath and CVAT build their controls from those capabilities and retain hints per image and target; video inputs also belong to an object and frame. Typed assistant actions start, stop or edit hints. Viewer annotation skills are filtered by the source's image, volume or video kind. Update calls the inference service directly, with the same revision and draft checks as assistant-triggered inference.

See [provider contracts](providers.md), [viewer setup](viewers.md), [verification](testing.md), [release checks](releasing.md), [current limitations](roadmap.md) and [development checks](../AGENTS.md#development).
