# Chat assistant

The coordinator interprets prompts and calls typed workspace tools. Configure annotation models separately under **Models**.

The assistant panel names the model answering in chat under its title, with where it runs: **local**, **OpenAI**, **Anthropic**, **Gemini** or **custom endpoint**. Hover over the name for the full model identifier.

[Project agent prompts](agents.md#open-a-preview-from-chat) open a preview in the workspace. For saved review decisions the assistant returns a proposal to [check and confirm in **Reviews**](annotation.md#review-annotations). A project that [requires a different reviewer](annotation.md#require-a-different-reviewer) limits the proposal to other people's revisions.

Assistant replies display Markdown tables, lists and code. Drag the assistant's left edge to resize it; the browser remembers the width. A focused divider also accepts arrow keys. Ask for a model's default training parameters to inspect its recipe settings.

Ask **List local models** or **List hosted models** to see where the project's annotation models process images. **Which local models can I use for spleen segmentation in this project?** also checks the target vocabulary. These questions read the project catalog directly. A listed endpoint may still need credentials, and an interactive model needs a spatial prompt.

Setup commands such as **Create a project**, **Import files** and **Configure a model** open the corresponding forms without a model call. You can edit the details before saving. A request to import a stated percentage of a sample dataset starts that import; it is not answered with a form. Chat creates a project directly only when the proposed name appears in the current request. A project created from chat starts without labels, also when the request mentions some: [labels are named](annotation.md#set-labeling-rules) when masks are generated or New label is started, and the reply says so. Where [only administrators create projects](security.md#accounts-and-projects), other accounts are not offered the project form or tool, and a request for a new project is answered with who can create one.

**Start training the Spleen U-Net** starts the existing training setup with that name, subject to the project role and training checks. If the name is missing or ambiguous, the assistant asks which setup you meant. You can put the exact setup name in quotes. For requests with additional settings, such as an epoch count, the coordinator interprets the whole request.

For a viewer request that names a segmentation model, the assistant can load the current viewer’s annotation tools first. Loading tools changes no selection and runs no prediction. A request to change an evaluation set can likewise start with its management tools.

Chat cannot fill holes in a mask or copy a contour to an adjacent slice. These edits stay in the viewer. Asking for either edit leaves the draft alone and starts no inference.

When several input boxes match **Remove the bounding box for spleen**, select one in the viewer first. Other hints stay in place. To remove every matching box, say **Remove all spleen boxes**. For localization boxes in Slicer, you can also narrow the request to the current slice.

In a viewer, **Undo**, **Redo** and **Save my draft** use native actions when available. For submissions use **Submit for review**. To clear a mask, name the target and scope, such as **Clear spleen on this slice** or **Clear all annotations in the selected region**. For a single review, say **Accept** or **Request changes**. The server checks these English commands against the current message. Use viewer controls for other languages or complex edits. A viewer that records review decisions handles these exact review commands without a model call; text after a colon or semicolon and a space, as in **Request changes: reason**, becomes the comment. A viewer opened to annotate records no review decision: asked for one, the assistant says that a decision is recorded in review mode, from **Reviews**, and tells a member without the reviewer role to choose **Submit for review**.

Chat has no tool for deleting a project, imported files or a model, or for undoing a workspace change. Exact requests such as **Delete this project** or **Delete the VISTA3D model**, and outside a viewer **Remove all images** or **Undo that**, are answered without a model call. The reply says where a project manager deletes it (**Delete** beside the project name, **Datasets → Delete selected files** or **Models**). For an undo it names the viewer's **Undo**, **Activity** for a running job and **Reviews** for a saved decision. Nothing is changed and every role gets the same reply. For other wording the coordinator gives the same reply through `explain_unavailable` rather than running a lookup or another action. An opening request that names nothing to act on, such as **Fix it** or **Go ahead**, is answered with a question.

A message that begins with “How do I”, “Why”, “Explain”, “Should I” or “What happens if” is a question. The assistant answers in words, may look up project data, and starts no action; ask for the action itself to run it. The workspace's own starter questions, **How do I get started?**, **How do I annotate a sample?** and **How do I review an annotation?**, are answered with fixed steps that name the workspace's pages, without a model call. A member is offered the question that fits their role.

A request to annotate never changes the project's default model. A model that only the assistant proposes never replaces your selected model or switches to a hosted one; name the model in your message to use it. In a viewer, a request that names no model uses the model selected in the viewer's panel. If none is selected there and the default for the request is a hosted model, nothing is sent: select a model in the viewer or name one in your message.

A chat request to annotate several images starts the batch only when your message names the model. A hosted model that you name opens the plan preview; images are sent only after you approve it. When you name no model, chat chooses none, not even the project's default: it opens [Generate masks](agents.md#open-a-preview-from-chat) with the labels and the number of cases filled in, and you choose the model there. The same dialog opens when you ask to generate masks, to preview or to choose before running. A request names its labels itself, and a name that is new to the project becomes a label when the batch starts or the dialog is confirmed. Results go to **Reviews** only when you ask to submit for review. A chat review decision on a video applies to the open clip, a clip you name, or the only clip awaiting review.

Say **Show annotation progress** for the counts shown in **Overview**. Lookups return summaries of up to 50 items and say how many were left out. If a conversation outgrows the model's context window, the assistant asks you to start a new conversation or ask a narrower question.

Say **Create an evaluation set named** followed by a name, or **Reserve 20% for evaluation**. To change a set, name it, or say “the evaluation set” when the project has one. To remove an unused evaluation set, say **Delete evaluation set** followed by its exact name. Sets with published references can be archived. Existing cases remain reserved for evaluation.

## Setup

Local Nemotron Lightning is the default:

```bash
uv run monailabel --assistant local --assistant-variant lightning
```

Use `--assistant-variant 4b` or `9b` for experimental smaller models. The workspace footer reports readiness and enables chat after a small tool-calling check succeeds; first startup can take several minutes. The check does not execute workspace actions. Weights are cached under `workspace/.cache/coordinator/`, or reused from the Hugging Face cache named by `HF_HOME` when it already holds the pinned snapshot.

Nano 4B selects the initial workflow without reasoning by default, reserving its output budget for the required tool response. Subsequent action steps retain reasoning. An explicit thinking setting overrides this default; `--no-assistant-thinking` disables reasoning throughout the conversation.

| Setting | Use |
| --- | --- |
| `--assistant-gpu 1` | Select the device when provisioning |
| `--assistant-gpu-memory-utilization 0.4` | Override the serving fraction |
| `MONAILABEL_ASSISTANT_TIMEOUT` | Override request timeout; defaults to 240 seconds for local ARM64, 180 for Responses assistants and 90 otherwise |
| `--no-assistant-thinking` | Disable reasoning where supported |

ARM64 serving fractions are 30% for Lightning, 15% for Nano 4B and 25% for Nano 9B; other platforms default to 80%. Leave memory for viewers, annotation and training. Run one coordinator at a time.

Measured on x86-64 at the default fraction, Lightning does not start on a 24 GB card and holds about 24 GB on a 32 GB card and 30 to 33 GB on larger ones; Nano 4B holds about 11 GB and Nano 9B about 21 GB at any fraction. A start that fails for lack of GPU memory says so in the workspace footer and names the ways out: a smaller variant, another GPU or a hosted assistant.

Changing a managed runtime's configuration requires stopping and removing its named cached container; weights remain cached. A stopped container that an earlier build made with another start command is replaced when the server starts. Default settings can reuse a recognized shared Lightning service on port 8001. Selecting another GPU or setting a memory override disables that reuse. See [Spark setup](spark.md).

An HTTP 5xx error means the model service failed while processing the request. Check that service's health and runtime logs, then retry once it is healthy.

For hosted or existing endpoints, set the API key in the server environment:

```bash
uv run monailabel --assistant openai --assistant-model gpt-6-astra
uv run monailabel --assistant anthropic --assistant-model YOUR_MODEL
uv run monailabel --assistant gemini --assistant-model YOUR_MODEL

uv run monailabel --assistant compatible \
  --assistant-base-url https://your-endpoint/v1 --assistant-model YOUR_MODEL \
  --assistant-key-env YOUR_API_KEY_ENV
```

Built-in key variables are `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and `GEMINI_API_KEY`. Omit `--assistant-key-env` for unauthenticated compatible endpoints. A custom `--assistant-base-url` with `openai`, `anthropic` or `gemini` needs `--assistant-key-env`; a built-in key is only sent to that provider's own API. Environment configuration uses `MONAILABEL_ASSISTANT_` followed by `PROVIDER`, `VARIANT`, `MODEL`, `BASE_URL`, `KEY_ENV`, `THINKING`, `TEMPERATURE`, `MAX_TOKENS`, `TIMEOUT`, `GPU` or `GPU_MEMORY_UTILIZATION`. The output budget `MAX_TOKENS` defaults to 8,192 for local Lightning and 4,096 otherwise.

With only `OPENAI_API_KEY`, GPT Astra runs the assistant and the predefined Astra annotation model connects directly to OpenAI. No NVIDIA API key or local Nemotron service is needed. OpenAI assistants use the [Responses API](https://developers.openai.com/api/docs/guides/function-calling). Hosted assistants must pass a tool-calling check before chat becomes ready; account credit, quota or authentication errors keep chat disabled and show the cause. After a temporary failure of that check (network, HTTP 5xx or rate limit) MONAI Label checks again automatically; no restart is needed.

For GPT Astra through the NVIDIA gateway, use the key from [NVIDIA Inference Hub](https://inference.nvidia.com/) in `NV_INFERENCE_API_KEY` and select the Responses endpoint.

```bash
uv run monailabel --assistant openai \
  --assistant-base-url https://inference-api.nvidia.com/v1 \
  --assistant-model azure/openai/gpt-6-astra \
  --assistant-key-env NV_INFERENCE_API_KEY
```

The key must have access to that gateway model. This uses NVIDIA gateway billing, separate from direct OpenAI API billing.

## Behavior and extension points

| Code | Responsibility |
| --- | --- |
| `core/chat.py` | Messages, tool calls and execution receipts |
| `providers/chat/` | Conversation adapters and local model recipes |
| `server/assistant_tools/` | Typed actions |
| `server/assistants.py` | Conversations, history and execution |

Services enforce permissions, geometry and revisions. Request receipts prevent duplicate execution. Jobs remain pending until completion. Output-limit responses execute no tool. Logs omit prompt content and credentials.

Workflow [skills](../packages/server/src/monailabel/server/resources/assistant/skills) are bundled with the server. To add one, copy an existing `SKILL.md`, use a `monailabel-` name, declare registered `allowed-tools`, and set `metadata.monailabel-context` to `workspace`, `project`, `project-workspace` or `viewer`. Use `project-workspace` for actions that must stay in the main web workspace, such as annotation batches. Optional `metadata.monailabel-collections` exposes read-only collections. Restart and run [checks](testing.md) after editing.

`allowed-tools` limits model context; it does not grant permissions. Uploaded data cannot install skills. Skill loading uses `purpose=action` for tool execution and `purpose=answer` for explanations. Actions require a tool call, `clarify_request` for missing input or `explain_unavailable` for a request no tool covers.

Claude models bind returned reasoning to the instructions, tool list and earlier messages of the request that produced it. The Anthropic adapter records that context with each reply and leaves earlier reasoning out of a request whose context differs, as happens when a loaded skill changes the tool list. Text and tool calls are replayed unchanged, and the reply's metadata records the number of blocks left out as `claude_thinking_omitted`. If the API still rejects replayed reasoning, the adapter resends once without it and records `claude_thinking_reset`.
