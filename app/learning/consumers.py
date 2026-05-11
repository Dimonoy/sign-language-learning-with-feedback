import asyncio
import json
import time
from collections import deque
from contextlib import suppress

from channels.generic.websocket import AsyncWebsocketConsumer
from django.conf import settings

from .inference import WlaslSignPredictor
from .lessons import LESSONS


class InferenceConsumer(AsyncWebsocketConsumer):
    async def connect(self):
        labels = [lesson["word"] for lesson in LESSONS]
        self.predictor = WlaslSignPredictor(
            labels=labels,
            model_path=settings.WLASL_RECOG_MODEL_PATH,
            window_size=16,
        )
        self.frame_buffer = deque(maxlen=self.predictor.window_size)
        self.prediction_timestamps = deque()
        self.throughput_window_seconds = 5.0
        self.inference_task = None
        self.has_pending_frames = False
        self.current_target = labels[0] if labels else None
        await self.accept()
        await self._send_json(
            {
                "type": "status",
                "status": "connected",
                "window_size": self.predictor.window_size,
            }
        )

    async def disconnect(self, close_code):
        if self.inference_task is not None:
            self.inference_task.cancel()
            with suppress(asyncio.CancelledError):
                await self.inference_task
            self.inference_task = None
        self.frame_buffer.clear()
        self.prediction_timestamps.clear()
        self.has_pending_frames = False
        self.current_target = None

    async def receive(self, text_data=None, bytes_data=None):
        if text_data is not None:
            await self._handle_text_payload(text_data)
            return

        if bytes_data is not None:
            self.frame_buffer.append(bytes_data)
            self.has_pending_frames = True
            self._start_inference_if_needed()
            return

        await self._send_json(
            {"type": "error", "message": "Unsupported message payload."}
        )

    async def _handle_text_payload(self, payload):
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            await self._send_json({"type": "error", "message": "Invalid JSON payload."})
            return

        message_type = data.get("type")
        if message_type != "set_target":
            await self._send_json({"type": "error", "message": "Unknown message type."})
            return

        target = data.get("target")
        if not isinstance(target, str):
            await self._send_json(
                {"type": "error", "message": "Target must be a string."}
            )
            return

        normalized_target = target.strip().upper()
        labels = self.predictor.labels
        if normalized_target not in labels:
            await self._send_json(
                {
                    "type": "error",
                    "message": f"Unknown target label: {normalized_target}",
                }
            )
            return

        self.current_target = normalized_target
        self.frame_buffer.clear()
        self.has_pending_frames = False
        await self._send_json({"type": "target_ack", "target": self.current_target})

    async def _send_json(self, payload):
        await self.send(text_data=json.dumps(payload))

    def _build_performance_metrics(self, inference_ms):
        now = time.perf_counter()
        self.prediction_timestamps.append(now)

        cutoff = now - self.throughput_window_seconds
        while self.prediction_timestamps and self.prediction_timestamps[0] < cutoff:
            self.prediction_timestamps.popleft()

        if len(self.prediction_timestamps) < 2:
            throughput = 0.0
        else:
            elapsed = self.prediction_timestamps[-1] - self.prediction_timestamps[0]
            throughput = (
                (len(self.prediction_timestamps) - 1) / elapsed if elapsed > 0 else 0.0
            )

        return {
            "inference_ms": round(inference_ms, 2),
            "throughput_fps": round(throughput, 2),
            "window_seconds": self.throughput_window_seconds,
        }

    def _start_inference_if_needed(self):
        if self.current_target is None or not self.frame_buffer:
            return
        if self.inference_task is not None and not self.inference_task.done():
            return
        self.inference_task = asyncio.create_task(self._run_inference_loop())

    async def _run_inference_loop(self):
        try:
            while self.has_pending_frames and self.current_target is not None:
                self.has_pending_frames = False
                frame_snapshot = list(self.frame_buffer)
                if not frame_snapshot:
                    return

                started_at = time.perf_counter()
                try:
                    prediction = await asyncio.to_thread(
                        self.predictor.predict,
                        self.current_target,
                        frame_snapshot,
                    )
                except ValueError as exc:
                    await self._send_json({"type": "error", "message": str(exc)})
                    continue

                inference_ms = (time.perf_counter() - started_at) * 1000.0
                await self._send_json(
                    {
                        "type": "prediction",
                        "frame_count": len(frame_snapshot),
                        "performance": self._build_performance_metrics(inference_ms),
                        **prediction,
                    }
                )
        finally:
            self.inference_task = None
            if self.has_pending_frames and self.current_target is not None:
                self._start_inference_if_needed()
