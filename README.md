# MONAI Label

MONAI Label helps teams annotate medical images and video, review each submission and train models on approved labels. This branch contains the 1.0 release candidate.

[Quickstart](#quickstart) · [Watch the demo](https://github.com/user-attachments/assets/4285a710-4f6d-4bfa-b296-b46babecf0e4)

[![Project overview showing annotation progress, the project's labels and a run of New label under Project agents](docs/assets/overview.png)](docs/assets/overview.png)

## System requirements

- Linux x86_64 or ARM64. On Jetson Thor, complete [NVIDIA's Docker setup](https://docs.nvidia.com/jetson/agx-thor-devkit/user-guide/0.1.0/setup_docker.html) first, including its default runtime setting.
- Follow the [ARM64 setup guide](docs/spark.md) for DGX Spark.
- [Python 3.12 or 3.13](https://www.python.org/downloads/). Development from source also uses [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Git](https://git-scm.com/downloads/).
- NVIDIA GPU with a CUDA 13-compatible driver and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). [GPU memory](#gpu-memory) says how much it needs.
- [Docker](https://docs.docker.com/engine/install/) for [local chat](docs/coordinator.md#setup). CVAT also uses Docker Compose and [FFmpeg](https://ffmpeg.org/).
- Internet access and approximately **100 GB of free disk space** for installation and the default local assistant. Allow more for datasets, additional models and training checkpoints.
- Modern browser. Slicer and QuPath run natively on localhost. Remote clients use a browser desktop hosted by the Linux server with Docker. No viewer installation is needed on remote clients.
- [Git](https://git-scm.com/downloads/) to build OHIF on first use. The build uses an installed [Node.js 24](https://nodejs.org/en/download) or later with [Corepack](https://github.com/nodejs/corepack), and otherwise [downloads a pinned Node.js release](docs/viewers.md#provisioning-and-platforms).
- Optional: an API key for a frontier model from OpenAI, Anthropic, Google or NVIDIA, to add a [hosted vision model](docs/providers.md#hosted-presets) for annotation or to run the [chat assistant](docs/coordinator.md#setup) on one. None is needed: the default models and assistant run locally.

### GPU memory

| You have | What runs on it |
| --- | --- |
| 16 GB | The annotation models and VISTA3D fine-tuning, with a hosted assistant or none. |
| 24 GB | Also the small local assistant (`--assistant-variant 4b`, about 11 GB), or nnU-Net training on its own. |
| 48 GB | The default local assistant (about 30 GB) beside the annotation models. |
| Two GPUs | The assistant on one (`--assistant-gpu 1`), models and training on the other. |

The default local assistant needs a card of 32 GB or more and leaves little room on a 32 GB one. Figures are measured on public CT volumes; larger images need more.

## Quickstart

From a source checkout on Ubuntu or Debian, with the [system requirements](#system-requirements) in place:

```bash
./setup.sh  # may ask for sudo
uv run monailabel
```

Other ways to start the server:

```bash
# Small local assistant, about 11 GB of GPU memory
uv run monailabel --assistant-variant 4b

# Hosted assistant with OPENAI_API_KEY set; anthropic and gemini work the same way
uv run monailabel --assistant openai --assistant-model YOUR_MODEL

# Reach the server from other devices over HTTPS
uv run monailabel --host 0.0.0.0 --https

# Assistant on a second GPU
uv run monailabel --assistant-gpu 1

# Workspace in another folder; the default is ./workspace
uv run monailabel --data-dir /path/to/workspace

# Another port; the default is 8000
uv run monailabel --port 8001
```

Open [localhost:8000](http://localhost:8000) and create the first administrator.

1. Choose **New** to create a project, then add data: **Import files**, **Sample datasets** or **Find series** for DICOMweb.
2. Open a sample from **Datasets**, annotate it in a viewer and submit it.
3. In **Reviews**, record **Good** or **Needs changes**.
4. Choose **Models → Training** to train a model on the accepted masks.

| Data | Viewer | Example |
| --- | --- | --- |
| CT or MRI | [3D Slicer](docs/viewers.md#slicer) or [OHIF](docs/viewers.md#ohif) | [Spleen CT](docs/prompts.md#radiology) |
| Microscopy | [QuPath](docs/viewers.md#qupath) | [Nuclei in a region](docs/prompts.md#pathology) |
| Video | [CVAT](docs/video.md) | [Track a tool](docs/prompts.md#endoscopy) |

New projects include VISTA3D, TotalSegmentator, SAM 2.1, MedSAM2 and nnInteractive, which run on the server's GPU. [Project agents](docs/agents.md) rank cases, generate masks and take a new label to a local model. A [hosted model](docs/providers.md#hosted-presets) and the [chat assistant](docs/prompts.md) are optional.

## Documentation

| Topic | Guides |
| --- | --- |
| Setup | [Install](docs/installation.md) · [Docker](docs/docker.md) · [DGX Spark](docs/spark.md) · [Chat assistant](docs/coordinator.md) · [Security and remote access](docs/security.md) |
| Use | [Datasets](docs/datasets.md) · [Annotate and review](docs/annotation.md) · [Viewers](docs/viewers.md) · [Video](docs/video.md) · [Project agents](docs/agents.md) · [Models and learning](docs/workflows.md) · [Example prompts](docs/prompts.md) |
| Extend | [Model providers and training recipes](docs/providers.md) · [Training workers](docs/workflows.md#training-workers) |
| Development | [Architecture and packages](docs/implementation.md) · [Verification](docs/testing.md) · [Release](docs/releasing.md) · [Limitations](docs/roadmap.md) |

MONAI Label uses Apache-2.0. See [third-party notices](THIRD_PARTY_NOTICES.md) and [screenshot and video credits](docs/assets/README.md) for separate terms.

## Citation

If you use MONAI Label in research, cite:

> Diaz-Pinto A, Alle S, Nath V, Tang Y, Ihsani A, Asad M, Pérez-García F, Mehta P, Li W, Flores M, Roth HR, Vercauteren T, Xu D, Dogra P, Ourselin S, Feng A, Cardoso MJ. MONAI Label: A framework for AI-assisted interactive labeling of 3D medical images. *Medical Image Analysis* 95, 103207 (2024). [doi:10.1016/j.media.2024.103207](https://doi.org/10.1016/j.media.2024.103207)

```bibtex
@article{DiazPinto2024monailabel,
  title   = {{MONAI Label}: A framework for {AI}-assisted interactive labeling of {3D} medical images},
  author  = {Diaz-Pinto, Andres and Alle, Sachidanand and Nath, Vishwesh and Tang, Yucheng and Ihsani, Alvin and Asad, Muhammad and P{\'e}rez-Garc{\'i}a, Fernando and Mehta, Pritesh and Li, Wenqi and Flores, Mona and Roth, Holger R. and Vercauteren, Tom and Xu, Daguang and Dogra, Prerna and Ourselin, Sebastien and Feng, Andrew and Cardoso, M. Jorge},
  journal = {Medical Image Analysis},
  volume  = {95},
  pages   = {103207},
  year    = {2024},
  doi     = {10.1016/j.media.2024.103207}
}
```

Cite also the work behind what you used: [MONAI](https://arxiv.org/abs/2211.02701), and the model, the viewer and the dataset. [Third-party notices](THIRD_PARTY_NOTICES.md#citations) lists the citation each one asks for.
