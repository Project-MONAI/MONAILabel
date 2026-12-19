# MONAI Label 1.0 system architecture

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
| Submitted | Reviewers inspect the exact revision, structure coverage and any quality flags. |
| Needs changes | A correction creates a new revision for review. |
| Accepted | The reviewed scope can enter an eligible snapshot or reviewed release. |

## Agent controls

| Agent | Output | User decision |
| --- | --- | --- |
| Dataset discovery | Series shortlist with exclusions by patient | Confirm the series to import |
| Case selection | Ranked cases with reasons and prediction counts | Choose cases, assign work or generate masks |
| Batch segmentation | Generated masks and shape checks | Inspect and edit in a viewer or send selected masks to pending review |
| Correction assistant | Suggested changes on neighboring slices | Choose slices, inspect the update or undo it |
| Second read | Areas of disagreement with another model | Record the review decision |
| Learning advisor | Eligible groups, new references and evaluation results | Configure a run or inspect regressions |

A preview checks eligibility and estimates model calls. Model-based rankings can score every eligible case. Remote runs require confirmation. See [selection methods and limits](agents.md#select-cases).

## Learning and release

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
    compare --> decision["Manager decides whether to change the default"]
    accepted --> gate["Check release and exclude reserved groups"]
    gate --> zip["Reviewed ZIP and offline verification"]
```

Each model owns a stable split. New cases from a known group follow that group. Independent evaluation sets stay out of every training run. Evaluation rejects known overlap with training. An explicit training override can allow unreviewed labels and records who authorized it.

Training preserves the base model and records the parent, configuration and snapshot for each derived version. A manager compares versions before promotion. A reviewed export packages the source, accepted references, provenance, dataset card and checksums. Original files can contain identifiers. Check privacy, permissions and licensing before distribution.

## Implementation references

[Package boundaries](implementation.md) · [Viewer setup](viewers.md) · [Verification](testing.md) · [Current limitations](roadmap.md)
