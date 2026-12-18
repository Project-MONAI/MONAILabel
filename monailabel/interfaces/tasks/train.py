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

from abc import ABCMeta, abstractmethod

from monailabel.config import settings
from monailabel.interfaces.datastore import Datastore
from monailabel.utils.others.generic import UnsafeConfigValueError


def check_tracking_uri(request):
    # Older clients echo the empty field from the training form. Only the server can set a destination.
    if request.get("tracking_uri") not in (None, ""):
        raise UnsafeConfigValueError("The tracking URI is configured by the server")


def get_tracking_backend(request, default):
    if not settings.MONAI_LABEL_TRACKING_ENABLED:
        return None
    tracking = request.get("tracking", default)
    if isinstance(tracking, list):
        tracking = tracking[0] if tracking else None
    # MONAI interprets other strings as paths to tracking configuration files.
    return "mlflow" if isinstance(tracking, str) and tracking.lower() == "mlflow" else None


class TrainTask(metaclass=ABCMeta):
    """
    Train Task
    """

    def __init__(self, description):
        self.description = description

    def info(self):
        return {"description": self.description, "config": self.config()}

    def config(self):
        return {}

    def stats(self):
        return {}

    @abstractmethod
    def __call__(self, request, datastore: Datastore):
        pass
