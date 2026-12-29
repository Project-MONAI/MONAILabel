# Securing a workspace

## Before sharing a server

1. Start on localhost and create the first administrator there. Keep first-time setup private, including behind any reverse proxy.
2. Limit network access to trusted users. Use [HTTPS](#https) before sending credentials or images over a network. With a reverse proxy, follow [Reverse proxies and HTTPS](#reverse-proxies-and-https).
3. Keep workspace files, backups, caches and viewer machines private. Uploaded DICOM headers, file names, group IDs and drafts may identify patients. The server launcher disables HTTP access logs. Configure proxies to omit URLs, cookies, authorization headers and request bodies from logs.
4. Review who can run native viewers and browser desktops. Viewer scripting requires trusted users. [Browser desktop server setup](viewers.md#browser-desktop-server-setup) describes who can start a desktop, how desktops are isolated and the settings that weaken the isolation or turn desktops off. Keep supporting services such as CVAT and Orthanc off public interfaces.

## Remote access

After the steps above, restart with `--host 0.0.0.0 --https --port 8000` or bind a specific interface. Connect using the server's hostname or IP address. On a phone, `localhost` refers to the phone.

By default the server answers to `localhost`, its host name and its detected LAN address. `MONAILABEL_ALLOWED_HOSTS` replaces that list: for a custom alias or a proxy, set it to every host name and address that clients use, including the detected ones. It does not change the listen address. Allow the chosen port through the firewall.

### HTTPS

Stop the running server, then start with:

```bash
uv run monailabel --host 0.0.0.0 --https
```

Open `https://YOUR_SERVER_IP:8000`. Certificates are generated under `workspace/.tls/` and reused on restart. The certificate covers localhost and the allowed host names and addresses above, as set before startup. Managed Slicer and QuPath sessions trust this certificate automatically.

For [voice input](viewers.md#voice-input) over HTTPS, copy **only `workspace/.tls/ca.crt`** to the browser device and import it into the browser or operating system's trusted certificate authorities, then restart the browser. Keep `ca.key` and `server.key` private. Clicking through an untrusted certificate warning is not a substitute for this trust step. No trust-store changes are made automatically.

For an existing certificate, use:

```bash
uv run monailabel --host 0.0.0.0 --ssl-certfile server.crt --ssl-keyfile server.key
```

Add `--hsts` to make browsers that have opened the workspace refuse plain HTTP for this host name. It affects every port of the host; see [Reverse proxies and HTTPS](#reverse-proxies-and-https).

## Reverse proxies and HTTPS

Configure the proxy to pass the public `Host` header unchanged and to set `X-Forwarded-For` and `X-Forwarded-Proto` itself. Set `MONAILABEL_ALLOWED_HOSTS` to the comma-separated hostnames or IP addresses clients use.

The server uses those two headers only on connections from a trusted proxy. By default the trusted proxies are the server's own machine, `127.0.0.1` and `::1`. For a proxy on another machine or in another container, list its address with `--trusted-proxy` or `MONAILABEL_TRUSTED_PROXIES`. Values are IP addresses or CIDR networks, separated by commas:

```bash
uv run monailabel --host 0.0.0.0 --trusted-proxy 10.0.0.5,172.18.0.0/16
```

The list replaces the default, so add `127.0.0.1` if there is also a proxy on the server's machine. The value `none` ignores the headers from every peer. No value trusts every address. The server does not start with a host name, a malformed address or an empty list. Uvicorn's `FORWARDED_ALLOW_IPS` variable has no effect.

Two checks depend on the client address: first-administrator setup is accepted only from the server's own machine, and sign-in attempts are limited per address. The server reads `X-Forwarded-For` from the right and uses the first address that is not a trusted proxy. Anything further left was sent by the client and is ignored. A loopback address reported by a proxy on another machine is not treated as the server's machine. List only addresses that clients cannot connect from, because a client inside a trusted network can report any address. With `none`, or behind a proxy that does not set `X-Forwarded-For`, every client has the proxy's address, so they share one sign-in limit and a proxy on the server's machine makes all of them look local.

`--hsts` or `MONAILABEL_HSTS=1` adds `Strict-Transport-Security: max-age=31536000` to HTTPS responses, without `includeSubDomains` or `preload`. HTTPS means `--https`, your own certificate, or `X-Forwarded-Proto: https` from a trusted proxy. The header is never sent over plain HTTP. It is off by default because a browser applies it to the host name on every port, so plain-HTTP services on other ports of the same host stop opening in that browser for a year. The browser also stops offering to continue past a certificate warning for that host.

## Accounts and projects

Administrators can access every project. By default a signed-in user can create a project and becomes its manager. Give each person their own account. Follow the [principle of least privilege](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html) when assigning project roles under **Team & roles**.

To keep project creation to administrators, start the server with `--project-creation administrators` or set `MONAILABEL_PROJECT_CREATION=administrators`. The default is `everyone`. With `administrators`, every other account receives HTTP 403 from each way of creating a project: the workspace form, the assistant and `POST /api/projects`. The workspace does not offer those actions to them, and the assistant has no project form or tool for them: it answers a request for a new project by saying that an administrator creates it. An administrator creates the project and assigns its roles under **Team & roles**. The server does not start with any other value.

| Role | Responsibilities |
| --- | --- |
| Manager | Manage membership, datasets, model selection, learning and jobs. Annotate and review. |
| Annotator | Annotate samples and cancel annotation jobs. |
| Reviewer | Inspect submissions, correct supported drafts and record review decisions. |

Every member of a project, whatever their role, can read its images, annotations, models and evaluation results, and can prepare and download a [reviewed release](agents.md#check-a-dataset-release). Give a role only to people who may hold the project's data.

Use **Team & roles → Remove access** to remove another non-administrator from this project. Their saved work and access to other projects remain intact. Check **Activity** separately for jobs already running. Removing access cannot recall files already downloaded to a viewer.

### Create and manage accounts

Administrators use **Team & roles → Accounts → Create user**, then **Assign roles** to grant manager, annotator or reviewer access to a project. Administrators can open **Team & roles** without a project to manage accounts. A new account has no project access until roles are assigned. With [single sign-on](#single-sign-on) configured, a person's first sign-in through the provider creates their account.

A username starts with a letter or digit and has up to 80 lowercase letters, digits and `. _ - @ +`; capitals are converted to lower case. Each person can change their own password under **Account**, which signs out their other sessions and tokens. An administrator can reset another account's password, disable or re-enable it, and grant or remove administrator access under **Team & roles → Accounts**. Administrators cannot disable or demote themselves, so one always remains. The manager role cannot be taken from a project's last active manager until another active member has it. An administrator can still remove that member or disable the account.

Disabling an account or resetting its password revokes its existing sessions. Disabling an account or removing a project member also ends that account's browser desktops. Reactivating it requires a fresh sign-in. A user who still has access can reconnect to a running browser desktop to recover a draft. A revoked viewer token stays revoked, so open a new viewer to resume authenticated work.

API equivalents: `POST /api/auth/users` and `PUT /api/projects/{project_id}/members`, with `user_id` and `roles` in the membership body. `PUT /api/auth/users/{user_id}` sets `active` or `is_admin`, `POST /api/auth/users/{user_id}/password` resets another account's password and `POST /api/auth/password` changes your own.

### Sessions and tokens

Browser sessions and issued tokens last 12 hours. A token created from another session with `POST /api/auth/token` cannot outlive 24 hours after the password or single sign-on sign-in it came from. The same limit applies to the credential of a native viewer or browser desktop, which keeps the sign-in time of the session that opened it; opening viewers never extends a sign-in. Signing out revokes the current session and the tokens created from it. **Account → Sign out everywhere** revokes every session and token of the account, including viewer tokens. A workspace, CVAT or desktop page left open after a different account signed in from the same browser is answered with HTTP 409 until it reloads.

**Account → Sessions** lists where the account is signed in, with what each session is for, when it started and when it expires: `Password sign-in`, `Single sign-on`, `API token`, `Slicer viewer`, `QuPath viewer`, `Slicer browser desktop` or `QuPath browser desktop`. **Sign out** on a row ends that session and the tokens created from it. The others keep working. Ending the session the page uses returns to the sign-in page. `GET /api/auth/sessions` and `DELETE /api/auth/sessions/{id}` do the same for the caller's own sessions and answer HTTP 404 for anyone else's. The list never contains a token. Each id is a SHA-256 hash of its token and cannot be used to sign in.

A viewer or browser desktop credential is separate from the browser session that opened it, so an open viewer can still save after that browser signs out. It ends when it expires, from its row under **Account → Sessions**, with **Sign out everywhere**, or when its browser desktop ends. Signing out a browser desktop's row leaves the desktop running without access to the server until it is ended under **Browser desktops**. A viewer launch that is still queued when its session ends receives no token.

The server limits failed or pending sign-ins in a rolling minute to eight per username from one client address, one hundred per username and forty per client address, with up to four concurrent sign-in checks. Password changes count towards the same limits. Each answer a [single sign-on](#single-sign-on) provider sends back counts towards the limit per client address until it has signed someone in. A throttled client receives HTTP 429 and a retry interval; a throttled single sign-on returns to the sign-in page with a message instead. Limits are held in memory and reset on restart.

The server rechecks access after waiting for an assistant response and before sending job updates. Binary viewer submissions are limited to one byte per source pixel or voxel. After the upload the server rechecks the account, project permission and source revision before saving changes. Account requests are limited to 8 KiB. Other API requests need an active session to send larger bodies. The API reference at `/docs` and `/redoc` requires sign-in and loads its scripts and styles from this server only. Each account can keep eight job event streams open.

### Reviews, drafts and readings

The assistant can propose a decision on saved reviews. The workspace requires confirmation and submits the original annotation and decision IDs. A stale revision or revoked review permission prevents the update.

With [**Require a different reviewer**](annotation.md#require-a-different-reviewer) on, an account receives HTTP 403 for a review decision on a revision it submitted, from the workspace, a viewer, the assistant or the API. This applies to managers and administrators.

Assignments require an eligible active member and grant no additional permissions. Removing membership or the required role clears the affected assignments.

The server stores [private mask drafts](viewers.md#recover-a-mask-draft) separately from project annotations, in the workspace database, so they can be present in backups. Only the owning account can retrieve them, with current edit permission in the matching annotation or review mode. Protect those files and any viewer-local QuPath projects. Deleting a sample removes its live workspace drafts.

Assigned readers seal separate copies of an [independent reading](annotation.md#ask-for-help-and-reconcile-readings). They are withheld until both readers finish; accounts with review permission can then download them for reconciliation while the pair is open. Cancel and reassign an unfinished reading pair if a reader loses access.

A pending mask-seeded refinement is accessible to its submitting account. Mask and hint bytes stay out of job metadata. Model input and output files can exist in the server's private temporary directory while the local worker is warm. Keep the server's temporary storage private. Downloaded masks are local copies and require the same care as the source.

Discussion pins, help requests and their source locations are visible to project members. Avoid patient identifiers in comments. The separation of drafts and readings applies within the application. Administrators with filesystem access can read the underlying data. Correction analytics are manager-only and aggregate eligible accepted work.

## Single sign-on

Single sign-on is off unless it is configured. With it, the sign-in page also offers **Sign in with …**, which signs a person in through an OpenID Connect provider with the authorization code flow and PKCE. Password sign-in keeps working. Accounts, project roles and sessions stay in MONAI Label; the provider only proves who the person is.

| Option | Environment variable | Meaning |
| --- | --- | --- |
| `--oidc-issuer` | `MONAILABEL_OIDC_ISSUER` | The provider's issuer URL, written exactly as the provider's discovery document states it. It must use `https`, except for a provider on the server's own machine. |
| `--oidc-client-id` | `MONAILABEL_OIDC_CLIENT_ID` | The client registered at the provider for this server. |
| `--oidc-client-secret-env` | `MONAILABEL_OIDC_CLIENT_SECRET_ENV` | The name of the environment variable that holds the client secret. Leave it out for a public client, which relies on PKCE alone. |
| `--oidc-name` | `MONAILABEL_OIDC_NAME` | The name on the sign-in button, up to 40 characters. The default is `single sign-on`. |
| `--oidc-username-claim` | `MONAILABEL_OIDC_USERNAME_CLAIM` | The ID token claim that becomes the username. The default is `preferred_username`, or `email` when the token has no `preferred_username`. |
| `--oidc-scopes` | `MONAILABEL_OIDC_SCOPES` | The scopes to request, separated by spaces and including `openid`. The default is `openid profile email`. |
| `--oidc-create-accounts` | `MONAILABEL_OIDC_CREATE_ACCOUNTS` | `yes`, the default, creates an account the first time a person signs in. `no` admits only people who already have an account from an earlier single sign-on. |

```bash
uv run monailabel --oidc-issuer https://login.example.org/realms/imaging --oidc-client-id monailabel --oidc-client-secret-env MONAILABEL_OIDC_CLIENT_SECRET --oidc-name "Example Hospital"
```

An option takes precedence over its environment variable. The issuer and the client ID are required as soon as one of these settings is present. The server does not start with a missing or malformed value, with an `http` issuer on another machine, or when the variable named for the client secret is not set. The secret itself is never an option value: set it in the server's environment, in the variable you name.

Register the redirect URI `https://<host>/api/auth/oidc/callback` at the provider, with exactly the scheme, host name and port that people use to open the workspace. The server builds this address from each request. The host name must pass `MONAILABEL_ALLOWED_HOSTS` and the scheme comes from the connection or from a [trusted proxy](#reverse-proxies-and-https), so configure both before turning single sign-on on. If people use more than one address, register each. An attempt must finish at the address it started from.

### What the server checks

The server reads the provider's endpoints, including the address of its signing keys, from the discovery document at `<issuer>/.well-known/openid-configuration` and uses the document only when its `issuer` equals the configured one. Its requests to the provider never follow a redirect and are limited in size and time. They ignore proxy settings in the environment, so the server must reach the provider directly. `SSL_CERT_FILE` or `SSL_CERT_DIR` name the certificate authorities for a provider with a private one.

Every attempt has its own `state`, `nonce` and PKCE verifier. They are kept in an encrypted `HttpOnly` cookie that the browser sends only to the single sign-on routes. It lasts ten minutes and is accepted once. A server restart ends the attempts in progress. When the provider's answer names its issuer in an `iss` parameter, that must be the configured issuer, and a provider that announces the parameter must send it. The ID token must be signed by one of the provider's published keys with RS256, RS384, RS512, PS256, PS384, PS512, ES256, ES384 or ES512, name the configured issuer and this client, be inside its validity period with one minute of leeway and carry the attempt's nonce. Unsigned tokens and tokens signed with a shared secret are refused. The server keeps no provider token and does not write the client secret, authorization codes or tokens to its log or to a response.

A sign-in that fails any check returns to the sign-in page with a short message. The reason is in the server log.

### Accounts

An account belongs to the provider's issuer and the `sub` claim it gives the person, never to a name. The first sign-in creates an account without a password, administrator access or project roles; assign roles under **Team & roles**. Single sign-on is refused until the first administrator exists.

The username comes from the configured claim of the ID token, in lower case, and must fit the username rules above. The provider must put that claim in the ID token; the server does not ask the provider for more profile data. `email` is used only when the provider marks it as verified with `email_verified`. A name with characters outside those rules is refused rather than altered. The account keeps its username when the name later changes at the provider.

Single sign-on never takes over an existing account. When the username already belongs to another account, including a local password account with the same name, the sign-in is refused and no account is linked. To resolve it, change the person's name at the provider or choose another `--oidc-username-claim`. Changing the issuer URL has the same effect for everyone: accounts from the earlier issuer are not matched, and their usernames stay taken.

A single sign-on account has no password. **Account** offers no password form for it, an administrator cannot reset one, and the password routes answer HTTP 409. A password sign-in with its username fails like any wrong password. Administrators can still disable or re-enable the account and grant or remove administrator access. A disabled account is refused at single sign-on too.

### Sessions and sign-out

A single sign-on session is an ordinary session with the same cookie, lifetime and limits, listed as `Single sign-on` under **Account → Sessions**. Signing out, here or with **Sign out everywhere**, ends the MONAI Label sessions only. The person stays signed in at the provider, so **Sign in with …** can sign them in again without asking for a password. On a shared computer, sign out at the provider as well.

The provider is asked only at sign-in. Removing a person at the provider stops new sign-ins but does not end a session that is already open, so also disable the MONAI Label account under **Team & roles → Accounts**.

## Training workers

A [training worker](workflows.md#training-workers) is another machine that trains runs for this server. Training on a worker copies that run's images and annotations to that machine for the length of the run, with the parent checkpoint when the run continues one. Register only machines the administrator controls, protect their disks and temporary folders like the server's, and remove a worker you no longer trust with **Team & roles → Training workers → Revoke**. With no worker registered, no training data leaves the server this way.

The server treats a worker as less trusted than itself and checks everything a worker sends:

- **Tokens.** Only an administrator creates a worker token, under **Team & roles → Training workers**. It is shown once and stored as a hash. A worker token is accepted on the worker routes under `/api/workers/` and nowhere else, including the routes that register and revoke workers. A browser session or an API token is refused on the worker routes. Revoking a worker takes effect with its next request and takes back the run it holds. At most 32 workers can be registered.
- **Leases.** A worker reads samples and parent checkpoints, and returns results, only for the run it holds, under a random lease. A lease held by another worker is answered like one that does not exist.
- **Results.** The server accepts only the files the run's recipe declares, under fixed names. Each file is streamed to a private folder with a size limit, 8 GiB for a checkpoint and 16 MiB for a JSON file, and must match the SHA-256 the worker states. Progress, log lines and the final state are limited in size and validated, and unknown fields are refused. The state must describe the run that was leased, with its recipe, settings and structures, and may name only the files that run returned.
- **Checkpoints.** Before a checkpoint is stored, a separate process without credentials or a GPU loads it with PyTorch's restricted loader (`weights_only=True`, with no additional allowed types). A file that needs anything beyond tensors and plain values is refused and is never unpickled by the server. nnU-Net imports the network and layer classes a plan names, so plan, dataset and fingerprint files are validated field by field and only the names this application's planner writes are accepted. Accepted files are stored under their SHA-256, so later loads read the bytes that were checked.
- **Transport.** The worker connects out; the server never connects to a worker. The worker requires HTTPS for any server other than its own machine unless it is started with `--insecure-http`, never follows a redirect, ignores proxy settings from the environment and refuses a server on another MONAI Label version, as the server refuses such a worker.

These checks cover what a returned file can do to the server, not how well the model segments. A worker can return a poorly trained or deliberately wrong model, so evaluate a new version on held-out cases before making it a default. What a worker reports about itself, such as its GPU name, platform and log lines, is shown as text. A worker trusts its server in turn: it trains with the settings, data and parent checkpoints the server sends, so point a worker only at a server you trust.

## Managed CVAT services

The [managed video editor](video.md) runs CVAT with its database, job queue, cache and permission service in Docker containers on the server. Only CVAT's API is published, on the loopback address, and browsers reach it through MONAI Label, which checks the session and the project role first.

Other programs on the server can still reach those containers on Docker's own network, so the database, queue and cache each require a password. The passwords are generated for the installation at first launch; the software ships none. They are saved in `credentials.env` under `.cache/cvat/` in the workspace with mode `0600` and reach the containers through that file, never through a command line or a log. MONAI Label does not start the services if the file is a link or if another account can read or change it. Docker Compose 2.23.1 or newer is required: older releases cannot keep CVAT's job scheduler from showing the queue password in the process list.

A service created before these passwords existed is changed in place at its next launch. The database is given its password before it accepts connections, the queue and cache restart with theirs, and the volumes that hold saved drafts are kept. To replace the passwords, delete `credentials.env` and open the editor: new ones are generated and applied the same way.

Anyone who can run Docker on the server can read these passwords from the containers, so keep Docker access to the server's administrators. CVAT's permission service takes no password. It holds no annotations, only CVAT's access rules, which it loads from CVAT and does not let a caller change. The account MONAI Label uses for CVAT's API is separate. Its password is random, stored encrypted in the workspace database and never shown.

When the editor cannot open, the page gives [the reason](video.md#troubleshooting). Every member of the project can read that reason, in the editor page and on the Activity page, so it describes a disk or a file in words and never gives a path on the server. The server log names the directory or file. An account outside the project and a request without a session learn nothing.

## Outbound data and credentials

Only administrators can register custom inference URLs, add DICOMweb connections or import directly by Orthanc series UID. Managers can use the hosted catalog and saved project archives. Check the scope of each archive account before sharing it with a project. [Restrict outbound network access](https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html) to approved destinations and review previously saved endpoints when upgrading.

Hosted models can send image data to a provider and incur charges on the configured account. Check the prediction count and destinations before approving an agent run. A [model comparison](workflows.md#compare-and-manage-evaluation-sets) sends held-out images to a model outside the server only after the person who starts it approves that in the page. Model disagreement ranking sends each unannotated pool image to both selected providers. Check project data handling requirements before selecting hosted models. General project instructions can accompany inference requests. Keep secrets and identifiers out of prompts and project guidance. The [conversation coordinator](coordinator.md) is configured separately. Review both before using sensitive data. Server keys can be available across projects. See [provider credentials](providers.md#credentials-and-configuration) for binding a custom environment key to a service.

A [mask check](agents.md#check-generated-masks-with-a-vision-model) sends images to a hosted vision model only after an annotator or manager approves a preview that states the number of cases, slices and images, the model and the receiving host. For each chosen slice it sends one cropped PNG image, the plain slice beside the same slice with the label's outline, together with the label's name and its note from the annotation guide. File names, patient and study identifiers, general project instructions and the rest of the volume are not sent. Pixels can still show burned-in text. The check sends no more images than the preview stated and records in its job how many images went to which model and host. It stops sending when the service refuses the request or the credential, or when three slices in a row go unanswered. The model's answer is untrusted: it is validated against a strict schema and shown as text. On its own it never changes a mask, a proposal, a revision or a review decision. A slice without a valid answer is listed for a person and never counts as passed.

When the person asks the check to [correct what it flags](agents.md#correct-what-the-check-flags), the preview also names the local model and states the largest number of images that can leave: each flagged slice that could be corrected is sent once more, as the local model drew it, to the same model and host. The local model runs on this server and receives nothing from outside it except a box: of the vision model's answer only the box around its corrected outline is used, as the local model's prompt, and only that box is stored. What the local model draws is kept only when the second answer passes it, and then as a new pending proposal that a person must still inspect and submit. The proposal it replaces is kept, marked rejected, and named by the new one. A mask with saved edits is refused before anything is sent, a mask that was edited, submitted or replaced while the check ran gets no corrected mask, and no submitted annotation, revision or review decision is changed. The approval covers the local model, so the check is refused when that model changed after the preview.

A [first annotation](agents.md#make-the-first-masks-of-a-label-with-a-hosted-vision-model) sends slices of unannotated volumes to a hosted vision model only after an annotator or manager approves a preview that states the number of cases, the largest number of images that can leave, the model, the receiving host, the label and the local model that draws the mask. Each request holds one whole slice as a PNG image, windowed for display, with the label's name and its note from the annotation guide. File names, patient and study identifiers, general project instructions and the rest of the volume are not sent. Pixels can still show burned-in text. Evaluation-only cases and the validation groups of the chosen training setup are never sent. The run counts every image before it leaves, stops at the number the preview stated and records in its job how many images of how many cases went to which model and host. It stops sending when the service refuses the request or the credential, or when three requests in a row go unanswered. The model's answer is untrusted: it is validated against a strict schema, its coordinates must lie inside the image, and of a located label only a box is used, as the prompt of a local model that runs on this server. The result is a pending proposal that names the hosted model, the slices that were sent and the model that drew the pixels. A person must inspect and submit it, and no annotation, revision or review decision is changed. A case whose label is not found, or whose answers disagree, gets no mask.

[New label](agents.md#take-a-label-from-first-annotations-to-a-local-model) is a manager's, including its settings, previews, runs and record. Nothing happens for a label until a manager confirms its start. After that New label [takes each next step itself](agents.md#going-on-by-itself) under that manager's account: it plans and runs the step through the same code as a manager's own confirmation, so the same permission, plan fingerprint and project version are checked, and it stops acting when that account no longer manages the project. It never reviews: generated masks wait for people. A manager turns this off and on for a label, and the label's record lists every step that was taken this way, with the time and the manager. Every project member can read how each started label stands, in one sentence with counts and the progress of the work under way, through `GET /api/projects/{project_id}/label-agents`; it holds no settings and changes nothing.

Two of its steps can send images, and both need a manager's approval of the receiving host. A manager gives it in the preview of the step, each time, or once for the label as a standing approval that needs a second confirmation and is recorded with the manager, the time and the host. The standing approval covers that host only and ends when the manager who gave it no longer manages the project. Without it New label does not take a step that sends images by itself: the optional check is left out, and first annotations that send images wait for a manager.

- **First annotations**, when no local specialist model supports the label or the label is treated as new, send what a first annotation sends, as described above: whole single slices, at most the number the preview states. Held-out cases are sent too and then wait for a person. Evaluation-only cases are never sent. Where a specialist supports the label, first annotations run on this server and send nothing.
- **Check with a vision model** sends what a mask check sends: one cropped image per chosen slice, and each corrected slice once more. With auto-accept on it sends every annotated slice of each mask.

The start, training and the comparison on held-out cases send nothing to a hosted model. Training runs on this server or on a [training worker](#training-workers) registered with it.

Every image that leaves for a hosted model is counted first, in a record kept apart from the project's working data. A row holds the project, the label IDs the request named, the purpose (annotation, classification, check or finding a label), the kind of job that sent it, the model's name and identifier, the receiving host, the number of images and requests and the time of the first and last one. It holds no case, file name, job ID or account, so it stays correct after samples and jobs are deleted, and it is removed with its project. An image whose count cannot be written is not sent. A label's record in New label shows the rows that name the label, among them a hosted model asked to find the label in a video frame. A request that names no label of the project, such as a box or 3D region asked for by a free-text target, is counted for its project only.

Auto-accept is off unless a manager turns it on for one label and confirms it. It accepts only inside a check of New label while the setting was on, which a manager confirmed or which New label took by itself under the standing approval to send images, and only a training case whose every annotated slice passed, the label's first and last slices as they were generated. Held-out and evaluation-only cases, cases without a place in the split, masks with saved edits, and any case with a flagged, unjudged or unanswered slice or a check that stopped early are left for a person. The decision is recorded under the reserved reviewer `new-label`, which is not an account and cannot sign in, with a comment that names the manager's setting, and a separate record keeps the manager, the time, the settings version, the check, the model and the slices. It is refused in a project that requires a different reviewer, and it stops when the account that turned it on no longer manages the project. A vision model's answer is untrusted here as elsewhere: an answer that is missing, malformed or anything other than a pass leaves the case for a person. A check can still pass a wrong slice, so [weigh the measured limit](agents.md#auto-accept) before turning it on. A manager can undo an automatic decision in **Reviews**.

A [reviewed release](agents.md#check-a-dataset-release) includes original source files and metadata, and a [DICOM SEG export](datasets.md#export-a-reviewed-dicom-segmentation) retains patient and study identifiers. Inspect identifiers, the intended recipient and the storage location, and confirm permitted use before sharing. Offline verification checks archive integrity and declared metadata. It cannot certify privacy or annotation quality.

## Backups and upgrades

On POSIX systems the server creates a new workspace directory with mode `0700` and new database and credential key files with mode `0600`. Check permissions on existing directories, shared volumes and backups separately. Use encrypted storage for sensitive data. Credential encryption covers saved secrets only.

Stop the server before taking a filesystem backup. Preserve the database, artifacts, matching `secrets.key` and any `.tls` keys together in a protected backup. Someone with both the database and `secrets.key` can decrypt saved credentials. If encrypted credentials exist and the key is missing, startup stops. Restore the matching key before restarting. Test recovery in an isolated directory.

Run the [dependency and regression checks](testing.md) before deploying an upgrade.
