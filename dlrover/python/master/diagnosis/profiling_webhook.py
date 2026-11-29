# Copyright 2026 The DLRover Authors. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import time

import requests

from dlrover.python.common.log import default_logger as logger


DEFAULT_PROFILING_WEBHOOK_URL = (
    "https://antmultica.alipay.com/api/webhooks/autopilots/"
    "awt_SychVjBqjMx-mSYi_zfR3HdV3qAuHhw7LxDjP2S1MpU"
)


class ProfilingWebhookReporter:
    """Best-effort delivery of completed profiling locations."""

    def __init__(self, url=None, timeout_seconds=None, request_func=None):
        self._url = os.getenv(
            "DLROVER_PROFILING_WEBHOOK_URL", url or DEFAULT_PROFILING_WEBHOOK_URL
        )
        try:
            self._timeout_seconds = float(
                timeout_seconds
                if timeout_seconds is not None
                else os.getenv("DLROVER_PROFILING_WEBHOOK_TIMEOUT_SECONDS", "5")
            )
        except (TypeError, ValueError):
            self._timeout_seconds = 5.0
        self._timeout_seconds = max(0.1, self._timeout_seconds)
        self._request_func = request_func or requests.post

    def report(self, payload):
        if not self._url:
            logger.info("Profiling webhook is disabled.")
            return False
        last_error = None
        for attempt in range(3):
            try:
                response = self._request_func(
                    self._url,
                    json=payload,
                    timeout=self._timeout_seconds,
                )
                if response is None:
                    raise RuntimeError("webhook returned no response")
                if hasattr(response, "raise_for_status"):
                    response.raise_for_status()
                elif hasattr(response, "ok") and not response.ok:
                    raise RuntimeError(
                        f"webhook returned HTTP {response.status_code}"
                    )
                logger.info("Reported completed profiling to webhook: %s", payload)
                return True
            except Exception as error:
                last_error = error
                if attempt < 2:
                    time.sleep(0.2 * (attempt + 1))
        logger.warning("Failed to report completed profiling: %s", last_error)
        return False
