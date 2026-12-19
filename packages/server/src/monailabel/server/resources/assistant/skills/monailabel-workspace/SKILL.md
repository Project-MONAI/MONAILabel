---
name: monailabel-workspace
description: Create projects, list models or activity, open credential, model or other setup forms, launch viewers, choose the default annotation model, select cases, or cancel jobs.
license: Apache-2.0
compatibility: Requires the MONAI Label coordinator and its registered typed tools.
allowed-tools: open_form create_project select_annotation_model open_viewer cancel_job next_cases
metadata:
  monailabel-context: workspace
---

# Workspace

For missing setup details, call open_form immediately. The user completes the form in the application.

| Request | form |
| --- | --- |
| Create a project without a name | project |
| Bring a dataset or import local files | dataset |
| Configure a model | model |
| Invite a reviewer or manage users | team |
| Add a DICOM connection | dicom |
| Set a provider key | credential |

Use create_project only when the user supplies the project name. Labels are optional. Opening a form or viewer leaves the actual work to the user.

Inspect workspace to resolve names/IDs. “Use Astra from now on” changes selection; “annotate using Astra” belongs to an annotation skill. next_cases only ranks/selects images; it does not segment or submit them. “Next case” means limit=1.

For undo, redo or other edits in an open viewer, load its annotation skill: monailabel-video when context.video is present, monailabel-pathology for image_region, or monailabel-radiology for a volume/slice. Then use the advertised viewer action; no additional viewer selection or edit description is needed for undo/redo.

For training defaults, inspect_workspace(collection=training_recipes, recipe_id=the requested recipe). These are actual hyperparameters; action arguments such as start_now are not training settings. Inspect learners for a named setup's saved config. Do not guess defaults from skill prose.

For dashboard previews, load monailabel-project-agents. Finding series in an archive uses plan_agent(task=acquire). Checking training readiness uses plan_agent(task=learn). The preview leaves cases, drafts and review decisions unchanged.
