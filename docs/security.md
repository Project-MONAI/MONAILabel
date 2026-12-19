# Securing a workspace

## Before sharing a server

1. Start on localhost and create the first administrator there. Keep first-time setup private, including behind any reverse proxy.
2. Limit network access to trusted users. Use [HTTPS](viewers.md#https) before sending credentials or images over a network. With a reverse proxy, preserve the public host and scheme, accept forwarded headers only from the proxy and set `MONAILABEL_ALLOWED_HOSTS` to the comma-separated hostnames or IP addresses clients use.
3. Keep workspace files, backups, caches and viewer machines private. Uploaded DICOM headers, file names, group IDs and drafts may identify patients. The server launcher disables HTTP access logs. Configure proxies to omit URLs, cookies, authorization headers and request bodies from logs.
4. Review who can run native viewers and [browser desktops](viewers.md). Native viewer scripting and host networking require trusted users. Keep supporting services such as CVAT and Orthanc off public interfaces.

## Accounts and projects

Administrators can access every project. A signed-in user can create a project and becomes its manager. Give each person their own account. Follow the [principle of least privilege](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html) when assigning project roles under **Team**.

| Role | Responsibilities |
| --- | --- |
| Manager | Manage membership, datasets, model selection, learning and jobs. Annotate and review. |
| Annotator | Annotate samples and cancel annotation jobs. |
| Reviewer | Inspect submissions, correct supported drafts and record review decisions. |

Use **Team → Remove access** to remove another non-administrator from this project. Their saved work and access to other projects remain intact. Check **Activity** separately for jobs already running. Removing access cannot recall files already downloaded to a viewer.

Disabling an account revokes its existing sessions. Reactivating it requires a fresh sign-in. A user who still has access can reconnect to a running browser desktop to recover a draft. A revoked viewer token stays revoked, so open a new viewer to resume authenticated work.

Browser sessions and issued tokens last 12 hours. Signing out revokes the current session. The server rechecks access after waiting for an assistant response and before sending job updates. Binary viewer submissions are limited to one byte per source pixel or voxel. After the upload the server rechecks the account, project permission and source revision before saving changes. Account requests are limited to 8 KiB. Other API requests need an active session to send larger bodies.

The server limits failed or pending sign-ins to eight per username and forty per client address in a rolling minute, with up to four concurrent sign-in checks. A throttled client receives HTTP 429 and a retry interval. Limits are held in memory and reset on restart.

The assistant can propose a decision on saved reviews. The workspace requires confirmation and submits the original annotation and decision IDs. A stale revision or revoked review permission prevents the update.

Assignments require an eligible active member and grant no additional permissions. Removing membership or the required role clears the affected assignments. Personal mask drafts require the owning account and current edit permission in the matching annotation or review mode. Draft content is stored in the workspace database and can be present in backups. Protect those files and any viewer-local QuPath projects. Deleting a sample removes its live workspace drafts.

The server stores [private mask drafts](annotation.md) separately from project annotations. Only the owner can retrieve them with the required project role. Assigned readers seal separate copies. Reviewers can download those copies only after both submissions and while the pair is open. A pending mask-seeded refinement is accessible to its submitting account. Mask and hint bytes stay out of job metadata. Model input and output files can exist in the server's private temporary directory while the local worker is warm. Keep the server's temporary storage private. Downloaded masks are local copies and require the same care as the source.

Discussion pins, help requests and their source locations are visible to project members. Avoid patient identifiers in comments. Independent masks are withheld until both readers finish, then available for reconciliation to accounts with review permission. This separation applies within the application. Administrators with filesystem access can read the underlying data. Cancel and reassign an unfinished reading pair if a reader loses access. Correction analytics are manager-only and aggregate eligible accepted work.

DICOM SEG downloads retain patient and study identifiers. Review the intended recipient and storage location before sharing them. Model disagreement ranking sends each unannotated pool image to both selected providers. Check project data handling requirements before selecting hosted models.

## Outbound data and credentials

Only administrators can register custom inference URLs, add DICOMweb connections or import directly by Orthanc series UID. Managers can use the hosted catalog and saved project archives. Check the scope of each archive account before sharing it with a project. [Restrict outbound network access](https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html) to approved destinations and review previously saved endpoints when upgrading.

Hosted models can send image data to a provider and incur charges on the configured account. Check the prediction count and destinations before approving an agent run. General project instructions can accompany inference requests. Keep secrets and identifiers out of prompts and project guidance. The [conversation coordinator](coordinator.md) is configured separately. Review both before using sensitive data. Server keys can be available across projects. See [provider credentials](providers.md#credentials-and-configuration) for binding a custom environment key to a service.

A [reviewed release](agents.md#check-a-dataset-release) includes original source files and metadata. Inspect identifiers and confirm permitted use before sharing. Offline verification checks archive integrity and declared metadata. It cannot certify privacy or annotation quality.

## Backups and upgrades

On POSIX systems the server creates a new workspace directory with mode `0700` and new database and credential key files with mode `0600`. Check permissions on existing directories, shared volumes and backups separately. Use encrypted storage for sensitive data. Credential encryption covers saved secrets only.

Stop the server before taking a filesystem backup. Preserve the database, artifacts, matching `secrets.key` and any `.tls` keys together in a protected backup. Someone with both the database and `secrets.key` can decrypt saved credentials. If encrypted credentials exist and the key is missing, startup stops. Restore the matching key before restarting. Test recovery in an isolated directory.

Run the [dependency and regression checks](testing.md) before deploying an upgrade.
