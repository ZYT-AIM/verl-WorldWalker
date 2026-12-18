# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
"""Real ZMQ regression tests for the TransferQueue 0.1.10 deadline fix."""

import importlib.util
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import zmq

try:
    from transfer_queue.storage.managers import base
    from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType
except ImportError as exc:
    raise unittest.SkipTest("requires TransferQueue") from exc

# Keep this CPU-only regression independent of verl's model and plugin imports.
_spec = importlib.util.spec_from_file_location(
    "tq_compat_under_test", Path(__file__).resolve().parents[2] / "verl/utils/transferqueue_compat.py"
)
compat = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compat)


class HandshakeTest(unittest.TestCase):
    def exchange(self, delay, timeout=0.25, interval=0.02, retries=3, method=None):
        context = zmq.Context()
        server = context.socket(zmq.ROUTER)
        server.linger = 0
        port = server.bind_to_random_port("tcp://127.0.0.1")
        stop = threading.Event()
        requests = []
        failures = []

        def serve():
            due = None
            identity = None
            try:
                while not stop.is_set():
                    if server.poll(5):
                        frames = server.recv_multipart()
                        identity = frames[0]
                        requests.append(ZMQMessage.deserialize(frames[1:]))
                        if due is None and delay is not None:
                            due = time.monotonic() + delay
                    if due is not None and time.monotonic() >= due:
                        response = ZMQMessage.create(
                            request_type=ZMQRequestType.HANDSHAKE_ACK, sender_id="test-controller", body={}
                        ).serialize()
                        server.send_multipart([identity, *response])
                        due = None
            except Exception as exc:
                failures.append(exc)
            finally:
                server.close()

        thread = threading.Thread(target=serve)
        thread.start()
        socket = context.socket(zmq.DEALER)
        socket.linger = 0
        manager = SimpleNamespace(
            controller_handshake_socket=socket,
            controller_info=SimpleNamespace(
                id="test-controller", ip="127.0.0.1", to_addr=lambda _: f"tcp://127.0.0.1:{port}"
            ),
            storage_manager_id="test-storage",
        )
        manager._send_handshake_requests = lambda: socket.send_multipart(
            ZMQMessage.create(request_type=ZMQRequestType.HANDSHAKE, sender_id="test-storage", body={}).serialize()
        )
        started = time.monotonic()
        error = None
        try:
            with patch.multiple(
                base,
                TQ_STORAGE_HANDSHAKE_TIMEOUT=timeout,
                TQ_STORAGE_HANDSHAKE_RETRY_INTERVAL=interval,
                TQ_STORAGE_HANDSHAKE_MAX_RETRIES=retries,
            ):
                try:
                    (method or compat._handshake_with_deadline)(manager)
                except TimeoutError as exc:
                    error = exc
        finally:
            elapsed = time.monotonic() - started
            stop.set()
            thread.join(2)
            socket.close()
            context.term()
        self.assertFalse(thread.is_alive())
        self.assertEqual(failures, [])
        return error, elapsed, len(requests)

    def test_prompt_ack(self):
        error, elapsed, _ = self.exchange(0)
        self.assertIsNone(error)
        self.assertLess(elapsed, 0.25)

    def test_ack_after_default_retry_budget(self):
        # The original method fails after ~3.5s despite a 30s configured timeout.
        error, elapsed, _ = self.exchange(4, timeout=6, interval=1)
        self.assertIsNone(error)
        self.assertGreaterEqual(elapsed, 4)
        self.assertLess(elapsed, 6)

    def test_missing_ack_reaches_deadline_and_raises(self):
        error, elapsed, requests = self.exchange(None)
        self.assertIsInstance(error, TimeoutError)
        self.assertIn("received no ACK", str(error))
        self.assertGreaterEqual(elapsed, 0.25)
        self.assertLess(elapsed, 1)
        self.assertEqual(requests, 4)  # initial request plus three retransmissions

    def test_deadline_before_retry_exhaustion_never_succeeds(self):
        error, elapsed, _ = self.exchange(None, timeout=0.1, interval=1)
        self.assertIsInstance(error, TimeoutError)
        self.assertLess(elapsed, 0.5)

    def test_zero_retries_still_waits_for_initial_ack(self):
        error, _, requests = self.exchange(0.05, retries=0)
        self.assertIsNone(error)
        self.assertEqual(requests, 1)

    def test_version_guard_and_repeated_install(self):
        original = base.StorageManager._do_handshake_with_controller
        try:
            with patch.object(compat, "version", return_value="0.1.11"):
                compat.patch_transferqueue_handshake()
                self.assertIs(base.StorageManager._do_handshake_with_controller, original)
            with patch.object(compat, "version", return_value="0.1.10"):
                compat.patch_transferqueue_handshake()
                compat.patch_transferqueue_handshake()
                self.assertIs(base.StorageManager._do_handshake_with_controller, compat._handshake_with_deadline)
        finally:
            base.StorageManager._do_handshake_with_controller = original


if __name__ == "__main__":
    unittest.main(verbosity=2)
