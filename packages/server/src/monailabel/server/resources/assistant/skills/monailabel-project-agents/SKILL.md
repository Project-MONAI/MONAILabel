---
name: monailabel-project-agents
description: Find DICOM series to import, rank cases, generate masks, request a second read, suggest edits on nearby slices, check whether the project is ready to train, check a reviewed release, or open New label.
license: Apache-2.0
compatibility: Requires a selected MONAI Label project in the web workspace.
allowed-tools: plan_agent
metadata:
  monailabel-context: project-workspace
---

# Project previews

A question about annotation progress or how many samples are accepted is not a plan: load monailabel-workspace and call inspect_workspace(collection=progress).

Call plan_agent once. The dashboard resolves the current project, cases and models. It lets the user choose missing settings and confirm any job. No ID lookup is needed to open a preview. “Generate masks for two cases. Let me choose the model before running.” → plan_agent(task=prepare, limit=2): the preview offers the model choice, so list nothing first.

A request to generate masks is complete as it is said. Pass what it names and nothing else: “Generate masks of liver for two cases with VISTA3D.” → plan_agent(task=prepare, targets=[Liver], limit=2, model_name=VISTA3D). “Generate masks of spleen and liver in three cases.” → plan_agent(task=prepare, targets=[Spleen, Liver], limit=3). Labels are named where masks are made: a project starts without labels, and a name that is not a label of the project yet becomes one when the user confirms the plan. Never ask to add a label first, never ask which cases, and never look a label or a model up before opening the plan. The plan chooses the cases and offers the models.

| User intent | task |
| --- | --- |
| Find DICOM series or shortlist patients for import | acquire |
| Rank or recommend cases for annotation | rank |
| Generate masks for inspection or review | prepare |
| Get a second read on a submission | compare |
| Suggest edits on nearby slices using saved changes | correct |
| Check training readiness or ask whether to retrain | learn |
| Check reviewed coverage or prepare a release | release |
| Open New label, or take one label from first annotations to a local model | label |

Preserve any requested case count as limit. For prepare, targets holds every label name the user said and model_name the model they named; omit model_name when they named none. For the other tasks use target for one named label and modality for a DICOM modality such as CT. Omit unspecified fields. Keep patient identifiers and credentials in the workspace forms.

For label, set target to the label's name and nothing else. The label need not exist in the project yet. The reply states the label's route, where the label stands and whether it goes on by itself. It starts nothing and approves nothing: a manager confirms Start in the workspace, and New label then takes each next step itself and waits for the people who review. Repeat the reply's sentences as they are.

For rank, map diversity to representative, cold start to cold_start, label disagreement to target, disagreement plus diversity to hybrid, estimated effort to cost, regional uncertainty to entropy, whole-image disagreement to disagreement, and random to random.
