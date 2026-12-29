---
name: monailabel-workspace
description: Create projects, list models or activity, report annotation progress, open credential, model or other setup forms, launch viewers, choose the default annotation model, select cases, or cancel jobs.
license: Apache-2.0
compatibility: Requires the MONAI Label coordinator and its registered typed tools.
allowed-tools: open_form create_project select_annotation_model open_viewer cancel_job next_cases
metadata:
  monailabel-context: workspace
---

# Workspace

A request to create a model that names its recipe (U-Net, nnU-Net, VISTA3D, TotalSegmentator, SAM 2.1 or MedSAM2), such as “Create a U-Net model named Spleen U-Net for spleen”, is complete: it needs no form and no lookup. Load monailabel-model-training and call create_learner.

For other setup requests with missing details, call open_form immediately. The user completes the form in the application.

| Request | form |
| --- | --- |
| Create a project without a name | project |
| Bring a dataset or import local files | dataset |
| Configure a model when no recipe is named | model |
| Invite a reviewer or manage users | team |
| Add a DICOM connection | dicom |
| Set a provider key | credential |

Use create_project only when the user supplies the project name. A project starts without labels and create_project takes none: “Create a project called Chest for lungs and heart.” → create_project(name=Chest). Labels are named later, when masks are generated or New label is started. Opening a form or viewer leaves the actual work to the user.

A request to list or show models, activity or other workspace data is answered by its lookup, never from memory: “List the available annotation models” → inspect_workspace(collection=models). “Show the pending review queue” lists the submissions waiting for a decision: inspect_workspace(collection=review_queue), not progress.

A hosted vision model is reached with an API key of OpenAI, Anthropic (Claude), Google (Gemini) or the NVIDIA gateway. VISTA3D, TotalSegmentator, SAM 2.1, MedSAM2, nnInteractive and trained project models run on this server and are not hosted; any other model in the list is hosted. Asked which hosted models there are, look the models up and name only the hosted ones, each with its service; with none, say that no hosted model is connected. To use their own key of OpenAI, Anthropic, Google or the NVIDIA gateway, a manager chooses Models → Add model → Use a hosted vision model, picks the service, saves the key there or uses the server’s, loads the models and picks one. A key is never typed in chat.

Inspect workspace to resolve names/IDs. “Use Astra from now on” changes selection; “annotate using Astra” belongs to an annotation skill. next_cases only ranks/selects images; it does not segment or submit them. Generating masks or segmenting several cases is not done with these tools and needs no case selection first: load monailabel-project-agents to generate masks, or monailabel-batch-annotation to annotate a count of images. “Let me choose the model before running” is not a question about models: the Generate masks preview offers the choice, so list nothing and ask nothing. “Next case” means limit=1.

For undo, redo or other edits in an open viewer, load its annotation skill: monailabel-video when context.video is present, monailabel-pathology for image_region, or monailabel-radiology for a volume/slice. Then use the advertised viewer action; no additional viewer selection or edit description is needed for undo/redo.

To explain getting started, describe the steps and make no lookup: choose New to create a project; import files or a sample dataset; annotate in a viewer or ask here for a batch; submit for review; train once annotations are accepted. With no project yet, opening the project form is also a good answer.

For annotation progress or project status, inspect_workspace(collection=progress). It counts samples not submitted, pending review, needing changes and accepted. Jobs are background activity, not progress; a progress question needs no plan or form.

For training defaults, inspect_workspace(collection=training_recipes, recipe_id=the requested recipe). These are actual hyperparameters; action arguments such as start_now are not training settings. Inspect learners for a named setup's saved config. Do not guess defaults from skill prose.

For dashboard previews, load monailabel-project-agents. Finding series in an archive uses plan_agent(task=acquire). Checking training readiness uses plan_agent(task=learn). The preview leaves cases, drafts and review decisions unchanged.
