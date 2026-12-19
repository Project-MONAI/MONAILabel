# Conversation coordinator

The coordinator interprets prompts and calls typed workspace tools. Configure annotation models separately under **Models**.

[Project agent prompts](agents.md#open-a-preview-from-chat) open a preview in the workspace. For saved review decisions the assistant returns a proposal. Check the exact revisions and confirm in **Reviews** to apply it.

Assistant replies display Markdown tables, lists and code. Drag the assistant's left edge to resize it; the browser remembers the width. A focused divider also accepts arrow keys. Ask for a model's default training parameters to inspect its recipe settings.

Exact setup commands such as **Create a project**, **Import files** and **Configure a model** open the corresponding forms without a model call. You can edit the details before saving. Chat creates a project directly only when the proposed name appears in the current request.

In a viewer, **Undo**, **Redo** and **Save my draft** use native actions when available. For submissions use **Submit for review**. To clear a mask, name the target and scope, such as **Clear spleen on this slice** or **Clear all annotations in the selected region**. For a single review, say **Accept** or **Request changes**. The server checks these English commands against the current message. Use viewer controls for other languages or complex edits.

Choose a default model separately from the request to annotate. Use **Models** to change a project default.

To remove an unused evaluation set, say **Delete evaluation set** followed by its exact name. Sets with published references can be archived. Existing cases remain reserved for evaluation.

## Setup

Local Nemotron Lightning is the default:

```bash
uv run monailabel --assistant local --assistant-variant lightning
```

Use `--assistant-variant 4b` or `9b` for experimental smaller models. The workspace footer reports readiness and enables chat after a small tool-calling check succeeds; first startup can take several minutes. The check does not execute workspace actions. Weights are cached under `workspace/.cache/coordinator/`.

Nano 4B selects the initial workflow without reasoning by default, reserving its output budget for the required tool response. Subsequent action steps retain reasoning. An explicit thinking setting overrides this default; `--no-assistant-thinking` disables reasoning throughout the conversation.

| Setting | Use |
| --- | --- |
| `--assistant-gpu 1` | Select the device when provisioning |
| `--assistant-gpu-memory-utilization 0.4` | Override the serving fraction |
| `MONAILABEL_ASSISTANT_TIMEOUT` | Override request timeout; defaults to 240 seconds for local ARM64, 180 for Responses assistants and 90 otherwise |
| `--no-assistant-thinking` | Disable reasoning where supported |

ARM64 serving fractions are 30% for Lightning, 15% for Nano 4B and 25% for Nano 9B; other platforms default to 80%. Leave memory for viewers, annotation and training. Run one coordinator at a time.

Changing a managed runtime's configuration requires stopping and removing its named cached container; weights remain cached. Default settings can reuse a recognized shared Lightning service on port 8001. Selecting another GPU or setting a memory override disables that reuse. See [Spark setup](spark.md).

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

Built-in key variables are `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and `GEMINI_API_KEY`. Omit `--assistant-key-env` for unauthenticated compatible endpoints. Environment configuration uses `MONAILABEL_ASSISTANT_` followed by `PROVIDER`, `VARIANT`, `MODEL`, `BASE_URL`, `KEY_ENV`, `THINKING` or `GPU_MEMORY_UTILIZATION`.

With only `OPENAI_API_KEY`, GPT Astra runs the assistant and the predefined Astra annotation model connects directly to OpenAI. No NVIDIA API key or local Nemotron service is needed. OpenAI assistants use the [Responses API](https://developers.openai.com/api/docs/guides/function-calling). Hosted assistants must pass a tool-calling check before chat becomes ready; account credit, quota or authentication errors keep chat disabled and show the cause.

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

`allowed-tools` limits model context; it does not grant permissions. Uploaded data cannot install skills. Skill loading uses `purpose=action` for tool execution and `purpose=answer` for explanations. Actions require a tool call or `clarify_request` for missing input.
