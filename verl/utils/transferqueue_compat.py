# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compatibility fixes for the pinned TransferQueue dependency."""

import time
from importlib.metadata import version


def _handshake_with_deadline(self) -> None:
    import zmq
    from transfer_queue.storage.managers import base
    from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType

    socket = self.controller_handshake_socket
    assert socket is not None, "controller_handshake_socket is not properly initialized"
    socket.connect(self.controller_info.to_addr("handshake_socket"))
    poller = zmq.Poller()
    poller.register(socket, zmq.POLLIN)

    deadline = time.monotonic() + base.TQ_STORAGE_HANDSHAKE_TIMEOUT
    self._send_handshake_requests()
    retries = 0
    next_retry = time.monotonic() + base.TQ_STORAGE_HANDSHAKE_RETRY_INTERVAL
    try:
        while True:
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError(
                    f"[{self.storage_manager_id}]: Handshake with controller {self.controller_info.id} "
                    f"({self.controller_info.ip}) received no ACK within "
                    f"{base.TQ_STORAGE_HANDSHAKE_TIMEOUT}s ({retries} retries)."
                )
            if retries < base.TQ_STORAGE_HANDSHAKE_MAX_RETRIES and now >= next_retry:
                self._send_handshake_requests()
                retries += 1
                next_retry = time.monotonic() + base.TQ_STORAGE_HANDSHAKE_RETRY_INTERVAL

            # Exhausting retransmissions must not shorten the ACK deadline. In
            # TQ 0.1.10 this otherwise turns the default 30s timeout into ~3.5s.
            wait = min(deadline - time.monotonic(), base.TQ_STORAGE_POLLER_TIMEOUT, 0.5)
            if retries < base.TQ_STORAGE_HANDSHAKE_MAX_RETRIES:
                wait = min(wait, next_retry - time.monotonic())
            events = dict(poller.poll(max(0, int(wait * 1000))))
            if events.get(socket, 0) & zmq.POLLIN:
                try:
                    response = ZMQMessage.deserialize(socket.recv_multipart(copy=False))
                    if response.request_type == ZMQRequestType.HANDSHAKE_ACK:
                        return
                except Exception as exc:
                    base.logger.warning("[%s]: Error receiving handshake response: %s", self.storage_manager_id, exc)
    finally:
        poller.unregister(socket)


def patch_transferqueue_handshake() -> None:
    """Install the deadline fix only for TQ 0.1.10, once in each process."""
    if version("TransferQueue") != "0.1.10":
        return
    from transfer_queue.storage.managers.base import StorageManager

    StorageManager._do_handshake_with_controller = _handshake_with_deadline
