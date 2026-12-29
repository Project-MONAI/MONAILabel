# Install MONAI Label

Use Linux and Python 3.12 or 3.13. Install the [system prerequisites](../README.md#system-requirements) for the viewers and models you need. When upgrading from 0.x, use a fresh environment; legacy apps and workspaces are not migrated automatically.

## Python package

Choose **Miniconda** or **venv** to create an environment, then install MONAI Label.

### Miniconda

[Miniconda](https://repo.anaconda.com/miniconda/) installs Python and conda. These Linux commands select the installer for your architecture:

```bash
curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-$(uname -m).sh -o miniconda.sh
bash miniconda.sh -b -p "$HOME/miniconda3"
source "$HOME/miniconda3/bin/activate"

conda create -n monailabel -c conda-forge python=3.12 pip -y
conda activate monailabel
```

### venv

[venv](https://docs.python.org/3/library/venv.html) is Python's environment tool. On Ubuntu 24.04, install Python and venv, then activate an environment:

```bash
sudo apt-get update && sudo apt-get install -y python3.12-venv
python3.12 -m venv .venv
source .venv/bin/activate
```

### Install and run

After the release candidate is published to PyPI:

```bash
pip install monailabel -U --pre
monailabel
```

Open [localhost:8000](http://localhost:8000). Create an administrator for an empty workspace or sign in to the existing one. If you expected an existing account, check the server address and data directory. Data is saved in `./workspace/`. Use `--data-dir /path/to/workspace` for another folder, such as a new empty one for a clean start, and run one server per folder. See [assistant setup](coordinator.md#setup) for chat configuration and [accounts and project roles](security.md#create-and-manage-accounts) to add people.

Use the same install command to upgrade. `--pre` includes release candidates; for stable releases, use `pip install monailabel -U`. Dependencies are installed automatically on Linux x86_64 and ARM64. In a new terminal, activate your environment before running `monailabel`.

## From source

Use the [source quickstart](../README.md#quickstart). See [build and release](releasing.md) for local wheels and installation checks.

See [Docker setup](docker.md) and [third-party licenses](../THIRD_PARTY_NOTICES.md).
