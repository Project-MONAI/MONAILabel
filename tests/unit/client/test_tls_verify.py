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

import datetime
import http.server
import importlib.util
import ipaddress
import os
import shutil
import ssl
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import requests
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from monailabel.client import client as main_client

BASE_DIR = os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", ".."))
ENV = "MONAI_LABEL_CLIENT_TLS_VERIFY"


class _Handler(http.server.BaseHTTPRequestHandler):
    def _reply(self):
        length = int(self.headers.get("content-length", 0) or 0)
        if length:
            self.rfile.read(length)
        body = b'{"name": "test"}'
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = do_PUT = _reply

    def log_message(self, *args):
        pass


def _self_signed(folder):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
            critical=False,
        )
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    cert_file, key_file = os.path.join(folder, "server.crt"), os.path.join(folder, "server.key")
    with open(cert_file, "wb") as fp:
        fp.write(cert.public_bytes(serialization.Encoding.PEM))
    with open(key_file, "wb") as fp:
        fp.write(
            key.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
            )
        )
    return cert_file, key_file


def _slicer_client():
    path = os.path.join(BASE_DIR, "plugins", "slicer", "MONAILabel", "MONAILabelLib", "client.py")
    spec = importlib.util.spec_from_file_location("slicer_monailabel_client_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cellprofiler_client():
    path = os.path.join(BASE_DIR, "plugins", "cellprofiler", "runvista2d.py")
    spec = importlib.util.spec_from_file_location("cellprofiler_client_under_test", path)
    module = importlib.util.module_from_spec(spec)
    # Only the host application's UI classes are stubbed. Use the plugin's actual network client.
    stubs = {
        "cellprofiler_core.module.image_segmentation": SimpleNamespace(ImageSegmentation=object),
        "cellprofiler_core.object": SimpleNamespace(Objects=object),
        "cellprofiler_core.setting.choice": SimpleNamespace(Choice=object),
        "cellprofiler_core.setting.text": SimpleNamespace(Text=object),
    }
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


class TestClientTlsVerify(unittest.TestCase):
    """An https server has to present a certificate that the client trusts, unless that is switched off."""

    @classmethod
    def setUpClass(cls):
        cls.base = os.path.realpath(tempfile.mkdtemp(prefix="monailabel_tls_"))
        cls.cert_file, key_file = _self_signed(cls.base)
        other = os.path.join(cls.base, "other")
        os.makedirs(other)
        cls.other_cert_file, _ = _self_signed(other)

        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(cls.cert_file, key_file)
        cls.server.socket = context.wrap_socket(cls.server.socket, server_side=True)
        cls.url = f"https://127.0.0.1:{cls.server.server_address[1]}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.clients = [main_client, _slicer_client(), _cellprofiler_client()]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        shutil.rmtree(cls.base, ignore_errors=True)

    def _calls(self, module):
        utils = module.MONAILabelUtils
        return (
            lambda: utils.http_method("GET", self.url, "/info/"),
            lambda: utils.http_multipart("POST", self.url, "/infer/model", {"params": "{}"}, {}),
        )

    def _env(self, value):
        env = {k: v for k, v in os.environ.items() if k != ENV}
        if value is not None:
            env[ENV] = value
        return patch.dict(os.environ, env, clear=True)

    def test_untrusted_certificate_is_refused_by_default(self):
        for module in self.clients:
            for call in self._calls(module):
                with self._env(None), self.assertRaises(module.MONAILabelClientException) as ctx:
                    call()
                self.assertIn(ENV, ctx.exception.msg)

    def test_certificate_of_another_server_is_not_enough(self):
        for module in self.clients:
            for call in self._calls(module):
                with self._env(self.other_cert_file), self.assertRaises(module.MONAILabelClientException):
                    call()

    def test_named_ca_file_is_trusted(self):
        for module in self.clients:
            for call in self._calls(module):
                with self._env(self.cert_file):
                    self.assertEqual(call()[0], 200)

    def test_check_can_be_switched_off(self):
        for module in self.clients:
            for call in self._calls(module):
                with self._env("false"):
                    self.assertEqual(call()[0], 200)

    def test_uploads_also_verify_certificates(self):
        for module in self.clients:
            for method in ("POST", "PUT"):
                args = (method, self.url, "/session", {}, [self.cert_file])
                with self.subTest(client=module.__name__, method=method):
                    with self._env(None), self.assertRaises(requests.exceptions.SSLError):
                        module.MONAILabelUtils.http_upload(*args)
                    with self._env(self.cert_file):
                        self.assertEqual(module.MONAILabelUtils.http_upload(*args)[0], 200)

    def test_setting_values(self):
        utils = main_client.MONAILabelUtils
        for value, expected in (
            (None, True),
            ("", True),
            ("true", True),
            ("1", True),
            ("False", False),
            ("0", False),
            ("no", False),
            ("/etc/ssl/my-ca.pem", "/etc/ssl/my-ca.pem"),
        ):
            with self._env(value):
                self.assertEqual(utils.tls_verify(), expected, value)


if __name__ == "__main__":
    unittest.main()
