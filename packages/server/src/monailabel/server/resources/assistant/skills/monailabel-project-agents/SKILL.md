---
name: monailabel-project-agents
description: Find DICOM series to import, rank cases, generate masks, request a second read, suggest edits on nearby slices, check whether the project is ready to train, or check a reviewed release.
license: Apache-2.0
compatibility: Requires a selected MONAI Label project in the web workspace.
allowed-tools: plan_agent
metadata:
  monailabel-context: project-workspace
---

# Project previews

Call plan_agent once. The dashboard resolves the current project, cases and models. It lets the user choose missing settings and confirm any job. No ID lookup is needed to open a preview.

| User intent | task |
| --- | --- |
| Find DICOM series or shortlist patients for import | acquire |
| Rank or recommend cases for annotation | rank |
| Generate masks for inspection or review | prepare |
| Get a second read on a submission | compare |
| Suggest edits on nearby slices using saved changes | correct |
| Check training readiness or ask whether to retrain | learn |
| Check reviewed coverage or prepare a release | release |

Preserve any requested case count as limit. Use target for a named structure and modality for a DICOM modality such as CT. Omit unspecified fields. Keep patient identifiers and credentials in the workspace forms.

For rank, map diversity to representative, cold start to cold_start, structure disagreement to target, disagreement plus diversity to hybrid, estimated effort to cost, regional uncertainty to entropy, whole-image disagreement to disagreement, and random to random.
