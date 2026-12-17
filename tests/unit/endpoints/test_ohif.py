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

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from monailabel.endpoints import ohif

from .context import BasicEndpointTestSuite


class TestEndPointOHIF(BasicEndpointTestSuite):
    def test_ohif(self):
        # The checkout may lack a built viewer. The wheel includes it.
        with tempfile.TemporaryDirectory() as directory, patch.object(ohif, "OHIF_DIR", directory):
            self.assertEqual(self.client.get("/ohif/").status_code, 404)
            Path(directory, "index.html").write_text("<html>viewer</html>")
            response = self.client.get("/ohif/")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.text, "<html>viewer</html>")


if __name__ == "__main__":
    unittest.main()
