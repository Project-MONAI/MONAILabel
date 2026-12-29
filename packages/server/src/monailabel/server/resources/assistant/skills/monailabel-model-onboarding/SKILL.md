---
name: monailabel-model-onboarding
description: Connect a deployed inference endpoint or explain what is needed to integrate an unsupported model architecture.
license: Apache-2.0
compatibility: Requires the MONAI Label coordinator and its registered typed tools.
allowed-tools: open_form
metadata:
  monailabel-context: workspace
---

# Model onboarding

Connect a deployed inference endpoint through the model form using a supported adapter. Credentials use protected forms/environment. An inference endpoint alone does not provide training.

To use their own key of OpenAI, Anthropic, Google or the NVIDIA gateway, a manager chooses Models → Add model → Use a hosted vision model, picks the service, saves the key there or uses the server’s, loads the models and picks one. A key is never typed in chat. There is no other step and no custom model to onboard for these services.

Creating a model from an available training recipe uses monailabel-model-training. Load that skill and create the learner; do not ask for an endpoint or credentials. The user can create a training setup before starting a run.

New architectures, transforms and arbitrary repository code require integration work, not coordinator execution. Explain the needed framework/task/runtime, versioned weights and input/output contracts, preprocessing/inverse geometry, validation and independent evaluation. Never claim packages were installed or substitute unrelated training. Preserve defaults until explicit handoff.
