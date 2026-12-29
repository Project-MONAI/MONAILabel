# Run with Docker

Follow the [system requirements](../README.md#system-requirements). Run these commands from the repository folder.

The same commands work on Linux x86_64, DGX Spark and Jetson Thor (ARM64); Docker selects the host architecture.

## Start

Compose uses the host network and listens on localhost by default. Prepare a private directory for the default workspace before starting the service.

```bash
mkdir -p -m 700 ./workspace
docker compose up -d --build
```

Open **http://localhost:8000** and create the administrator. Data and downloads are saved in `./workspace/`, the same default as a source installation. The [Compose file](../compose.yaml) configures the mounts and networking needed by managed services and viewers.

## Everyday commands

```bash
# Start again
docker compose up -d

# Stop
docker compose stop

# Restart
docker compose restart

# View logs
docker compose logs -f
```

After updating the source, run `docker compose up -d --build` again. Stopping or rebuilding the container keeps your workspace.

## Deployment settings

Defaults work without configuration. To change the workspace or port, put these optional settings in `.env` in the repository folder, then run `docker compose up -d`:

```dotenv
MONAILABEL_WORKSPACE_DIR=/absolute/path/to/workspace
MONAILABEL_PORT=8000
```

`MONAILABEL_ALLOWED_HOSTS`, `MONAILABEL_TRUSTED_PROXIES`, `MONAILABEL_HSTS`, `MONAILABEL_INTERACTIVE_JOBS`, `MONAILABEL_BACKGROUND_JOBS`, `MONAILABEL_MAX_SLIDE_BYTES`, `MONAILABEL_PROJECT_CREATION`, `MONAILABEL_DESKTOP_LIMIT`, `MONAILABEL_DESKTOP_NETWORK` and `MONAILABEL_ORTHANC_URL` are passed to the container when they are set in `.env` or the shell. The two job settings are the [worker counts of each job lane](implementation.md#services-and-storage). `MONAILABEL_MAX_SLIDE_BYTES` is the [largest whole slide file](datasets.md#whole-slides) an import accepts. `MONAILABEL_PROJECT_CREATION=administrators` [keeps project creation to administrators](security.md#accounts-and-projects). A reverse proxy in another container connects from that container's address, not from localhost. List that address or its Docker network in `MONAILABEL_TRUSTED_PROXIES`; see [Reverse proxies and HTTPS](security.md#reverse-proxies-and-https).

The [single sign-on](security.md#single-sign-on) settings `MONAILABEL_OIDC_ISSUER`, `MONAILABEL_OIDC_CLIENT_ID`, `MONAILABEL_OIDC_CLIENT_SECRET_ENV`, `MONAILABEL_OIDC_NAME`, `MONAILABEL_OIDC_USERNAME_CLAIM`, `MONAILABEL_OIDC_SCOPES` and `MONAILABEL_OIDC_CREATE_ACCOUNTS` are passed the same way. For a client with a secret, export `MONAILABEL_OIDC_CLIENT_SECRET` in your shell and name that variable in `.env`:

```dotenv
MONAILABEL_OIDC_ISSUER=https://login.example.org/realms/imaging
MONAILABEL_OIDC_CLIENT_ID=monailabel
MONAILABEL_OIDC_CLIENT_SECRET_ENV=MONAILABEL_OIDC_CLIENT_SECRET
```

For GPT Astra, export `OPENAI_API_KEY` in your shell and add these settings to `.env`:

```dotenv
MONAILABEL_ASSISTANT_PROVIDER=openai
MONAILABEL_ASSISTANT_MODEL=gpt-6-astra
```

Run `docker compose up -d` to apply environment changes. The same key enables direct Astra annotation. See [assistant setup](coordinator.md#setup).

For LAN access, follow [Securing a workspace](security.md#remote-access). Append `"--https"` to the service's `command` in `compose.yaml`, set `MONAILABEL_HOST=0.0.0.0` in `.env` and restrict the port to trusted devices. Run `docker compose up -d` to apply both settings.

- Run one server per workspace. Back up the whole workspace, including `secrets.key`.
- Managed services use the host Docker socket. Access to the Docker daemon can give control over the host. Use a trusted machine and review [Docker Engine security](https://docs.docker.com/engine/security/) and [workspace security](security.md) before sharing it.
- Workspace files are owned by the container's root user.
- [Browser desktops](viewers.md#browser-desktop-server-setup) start as separate containers without a network. Each reaches the server through a socket under `/tmp/monailabel-sockets`, which the Compose file mounts at the same path in the server container and on the host.
- License notices and the dependency inventory are under `/usr/share/monailabel/` inside the image. [Release checks](releasing.md#prepare-a-release) include a check of a built image.
