# MONAI Label

MONAI Label helps teams annotate medical images and video, review each submission and train models on approved labels. This branch contains the 1.0 release candidate.

[Quickstart](#quickstart) · [Watch the demo](docs/assets/README.md#demo-video) · [Guides](#documentation)

[![Project overview showing annotation progress, the project's labels and a run of New label under Project agents](docs/assets/overview.png)](docs/assets/overview.png)

## Quickstart

From a source checkout on Ubuntu or Debian, install the [prerequisites](#system-requirements) and run these commands. The setup script may request administrator access for system dependencies.

```bash
./setup.sh
uv run monailabel
```

Open [localhost:8000](http://localhost:8000). Sign in to the workspace. An empty workspace asks you to create its first administrator. If you expected an existing account, check the server address and data directory.

Choose a project in the sidebar. On a narrow screen, open **Menu** to switch projects or pages. The **Assistant** button opens and closes the conversation. On small screens, press Escape or tap outside the assistant to return to your page.

1. Choose **New** to create a project. Choose **Import files** for local data, **Sample datasets** for public examples or **Find series** for DICOMweb.
2. Use **Overview** to pick the next task. **Rank cases** can suggest a diverse batch before a model is trained. **Generate masks** runs a model on eligible cases.
3. Open a sample from **Datasets** or **My Work**. Edit and submit it in a viewer. You can also select unchanged [generated masks](docs/assets/generated-masks.png) in **My Work** and confirm **Send to pending review**.
4. In **Reviews**, inspect the submitted revision and record **Good** or **Needs changes**. Regions and video ranges have separate decisions.
5. Choose **Models → Training** to train a derived model or **Overview → Check release** to package reviewed data. [Verify a download offline](docs/agents.md#verify-a-download-offline) before using it elsewhere.

| Data | Viewer | Example |
| --- | --- | --- |
| CT or MRI | [3D Slicer](docs/viewers.md#slicer) or [OHIF](docs/viewers.md#ohif) | [Spleen CT](docs/prompts.md#radiology) |
| Microscopy | [QuPath](docs/viewers.md#qupath) | [Nuclei in a region](docs/prompts.md#pathology) |
| Video | [CVAT](docs/video.md) | [Track a tool](docs/prompts.md#endoscopy) |

The controls work without chat. To use the [assistant prompts](docs/prompts.md), wait for **Assistant ready**. New projects include VISTA3D, TotalSegmentator CT and MRI, SAM 2.1, MedSAM2 and nnInteractive. Configured accounts can also provide GPT Astra, Claude Fable and Gemini. Check [provider access and data handling](docs/providers.md#hosted-presets) before using hosted models.

## System requirements

- Linux x86_64 or ARM64. On Jetson Thor, complete [NVIDIA's Docker setup](https://docs.nvidia.com/jetson/agx-thor-devkit/user-guide/0.1.0/setup_docker.html) first, including its default runtime setting.
- Follow the [ARM64 setup guide](docs/spark.md) for DGX Spark.
- [Python 3.12 or 3.13](https://www.python.org/downloads/). Development from source also uses [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Git](https://git-scm.com/downloads/).
- NVIDIA GPU with a CUDA 13-compatible driver and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Default nnU-Net training targets 24 GB of available memory.
- [Docker](https://docs.docker.com/engine/install/) for [local chat](docs/coordinator.md#setup). CVAT also uses Docker Compose and [FFmpeg](https://ffmpeg.org/).
- Internet access and approximately **100 GB of free disk space** for installation and the default local assistant. Allow more for datasets, additional models and training checkpoints.
- Modern browser. Slicer and QuPath run natively on localhost. Remote clients use a browser desktop hosted by the Linux server with Docker. No viewer installation is needed on remote clients.
- [Git](https://git-scm.com/downloads/) to build OHIF on first use. The build uses an installed [Node.js 24](https://nodejs.org/en/download) or later with [Corepack](https://github.com/nodejs/corepack), and otherwise [downloads a pinned Node.js release](docs/viewers.md#provisioning-and-platforms).

## Workspace

The default directory is `workspace/`. To use another directory, start the server with `uv run monailabel --data-dir /path/to/workspace`. Run one server per directory. To test with a clean workspace, select a new empty directory. A separate project is enough to start a new dataset with your existing account.

Read the [security guide](docs/security.md) before connecting other devices. Use [HTTPS](docs/security.md#https) for remote access.

## Documentation

| Topic | Guides |
| --- | --- |
| Setup | [Install](docs/installation.md) · [Docker](docs/docker.md) · [DGX Spark](docs/spark.md) · [Chat assistant](docs/coordinator.md) · [Security and remote access](docs/security.md) |
| Use | [Datasets](docs/datasets.md) · [Annotate and review](docs/annotation.md) · [Viewers](docs/viewers.md) · [Video](docs/video.md) · [Project agents](docs/agents.md) · [Models and learning](docs/workflows.md) · [Example prompts](docs/prompts.md) |
| Extend | [Model providers and training recipes](docs/providers.md) · [Training workers](docs/workflows.md#training-workers) |
| Development | [Architecture and packages](docs/implementation.md) · [Verification](docs/testing.md) · [Release](docs/releasing.md) · [Limitations](docs/roadmap.md) |

MONAI Label uses Apache-2.0. See [third-party notices](THIRD_PARTY_NOTICES.md) and [screenshot credits](docs/assets/README.md) for separate terms.

For research, cite [MONAI Label: A framework for AI-assisted interactive labeling of 3D medical images](https://doi.org/10.1016/j.media.2024.103207).
