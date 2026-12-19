# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Encrypted provider credentials; the database stores no plaintext API keys."""

import os
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

from monailabel.core.dicom import DicomConnection
from monailabel.core.errors import DomainError
from monailabel.core.models import Credential, Record
from monailabel.server.storage import Session, Store


class EncryptedCredential(Record):
    ciphertext: str


class Secrets:
    def __init__(self, store: Store, directory: Path):
        self.store = store
        key = directory / "secrets.key"
        if not key.exists():
            if store.list(EncryptedCredential):
                raise DomainError(
                    "Restore secrets.key from the matching workspace backup before starting."
                )
            with os.fdopen(
                os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
            ) as stream:
                stream.write(Fernet.generate_key())
        self.cipher = Fernet(key.read_bytes())

    @staticmethod
    def _dicom_ids(session: Session, project_id: str) -> set[str]:
        # Use the actual links, including those in older workspaces. The
        # credential display name is editable and cannot establish its purpose.
        return {
            c.credential_id for c in session.list(DicomConnection, project_id) if c.credential_id
        }

    def model_keys(self, project_id: str) -> list[Credential]:
        with self.store.transaction() as session:
            excluded = self._dicom_ids(session, project_id)
            return [c for c in session.list(Credential, project_id) if c.id not in excluded]

    def insert(self, session: Session, project_id: str, name: str, value: str) -> Credential:
        credential = Credential(project_id=project_id, name=name)
        session.insert(credential)
        session.insert(
            EncryptedCredential(
                id=credential.id, ciphertext=self.cipher.encrypt(value.encode()).decode()
            )
        )
        return credential

    def _model_key(self, session: Session, project_id: str, identifier: str) -> Credential:
        credential = session.get(Credential, identifier)
        if credential.project_id != project_id or identifier in self._dicom_ids(
            session, project_id
        ):
            raise DomainError("This model key is unavailable in this project.", status=403)
        return credential

    def save(
        self, project_id: str, name: str, value: str, identifier: str | None = None
    ) -> Credential:
        if not name.strip() or not value.strip():
            raise DomainError("A credential name and API key are required.")
        with self.store.transaction() as session:
            if not identifier:
                return self.insert(session, project_id, name, value)
            previous = self._model_key(session, project_id, identifier)
            credential = previous.model_copy(update={"name": name})
            session.update(credential)
            session.update(
                EncryptedCredential(
                    id=credential.id, ciphertext=self.cipher.encrypt(value.encode()).decode()
                )
            )
        return credential

    def resolve(self, project_id: str, identifier: str) -> str:
        with self.store.transaction() as session:
            self._model_key(session, project_id, identifier)
            return self._decrypt(session, identifier)

    def resolve_dicom(self, connection: DicomConnection) -> str:
        with self.store.transaction() as session:
            saved = session.get(DicomConnection, connection.id)
            if saved != connection or not saved.credential_id:
                raise DomainError("DICOM credentials are unavailable for this server.", status=403)
            credential = session.get(Credential, saved.credential_id)
            if credential.project_id != saved.project_id:
                raise DomainError("Credential belongs to another project.", status=403)
            return self._decrypt(session, credential.id)

    def _decrypt(self, session: Session, identifier: str) -> str:
        encrypted = session.get(EncryptedCredential, identifier)
        try:
            return self.cipher.decrypt(encrypted.ciphertext.encode()).decode()
        except InvalidToken:
            raise DomainError(
                "Cannot decrypt the credential. Check the workspace key and backup.", status=503
            ) from None
