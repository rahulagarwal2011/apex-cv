"""Robotic camera client with RTSP/USB capture + WebSocket streaming.

Connects to a camera source, captures frames at the configured FPS,
streams JPEG bytes over WebSocket to the inference server.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import cv2
import websockets
from loguru import logger
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from src.config import settings

console = Console()


class CameraClient:
    """Real-time camera capture and WebSocket streaming client."""

    def __init__(
        self,
        source: str | int | None = None,
        lot: str = "unknown",
        ws_url: str = "ws://localhost:8000/ws/infer",
        fps_limit: int | None = None,
    ) -> None:
        """Initialise camera client.

        Args:
            source: RTSP URL (str) or webcam index (int). Uses config default if None.
            lot: Lot/batch identifier.
            ws_url: WebSocket server URL.
            fps_limit: Maximum FPS to capture.
        """
        self.source = source if source is not None else settings.inference.rtsp_url
        self.lot = lot
        self.ws_url = ws_url
        self.fps_limit = fps_limit or settings.inference.fps_limit
        self.frame_delay = 1.0 / self.fps_limit
        self.image_number: int = 0
        self._cap: cv2.VideoCapture | None = None

    def connect(self) -> None:
        """Open the camera VideoCapture.

        Raises:
            ConnectionError: If camera cannot be opened within 5 seconds.
        """
        logger.info("Connecting to camera source: {}", self.source)
        src: str | int = self.source
        if isinstance(src, str) and src.isdigit():
            src = int(src)

        self._cap = cv2.VideoCapture(src)
        if not self._cap.isOpened():
            raise ConnectionError(f"Failed to open camera source: {self.source}")

        # Allow camera to warm up
        for _ in range(10):
            ret, _ = self._cap.read()
            if ret:
                break
            time.sleep(0.1)

        logger.info("Camera connected: {}", self.source)

    async def stream_to_websocket(self) -> None:
        """Capture frames and stream to WebSocket inference server."""
        if self._cap is None:
            self.connect()

        retry_delay: float = 1.0
        max_retry: float = 60.0
        status_table = Table(title="APEX-V5 Camera Client", show_header=False)
        status_table.add_column("Metric", style="cyan")
        status_table.add_column("Value", style="green")

        while True:
            try:
                async with websockets.connect(self.ws_url) as ws:
                    logger.info("Connected to inference server at {}", self.ws_url)
                    retry_delay = 1.0

                    with Live(status_table, refresh_per_second=4, console=console) as live:
                        while True:
                            t0 = time.perf_counter()
                            ret, frame = self._cap.read()
                            if not ret:
                                logger.warning("Frame dropped — reconnecting camera...")
                                break

                            self.image_number += 1
                            success, jpeg = cv2.imencode(
                                ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85],
                            )
                            if not success:
                                continue

                            await ws.send(jpeg.tobytes())

                            try:
                                response = await asyncio.wait_for(ws.recv(), timeout=5.0)
                                data = json.loads(response)

                                defective = data.get("is_defective", False)
                                score = data.get("anomaly_score", 0.0)
                                latency = data.get("inference_time_ms", 0.0)

                                status_table.rows = []
                                status_table.add_row("Lot", self.lot)
                                status_table.add_row("Frames", str(self.image_number))
                                status_table.add_row("Status", "[red]DEFECTIVE" if defective else "[green]PASS")
                                status_table.add_row("Score", f"{score:.4f}")
                                status_table.add_row("Latency", f"{latency:.1f}ms")
                                status_table.add_row("FPS", f"{1.0 / (time.perf_counter() - t0):.1f}")

                                if defective:
                                    console.print(
                                        Panel(
                                            f"[red]DEFECT DETECTED[/red]\n"
                                            f"Frame #{self.image_number}\n"
                                            f"Score: {score:.4f} (threshold: {data.get('threshold_used', 0.5)})\n"
                                            f"Latency: {latency:.1f}ms",
                                            title="Alert",
                                        )
                                    )

                            except asyncio.TimeoutError:
                                logger.warning("No response from server")

                            # Throttle to configured FPS
                            elapsed = time.perf_counter() - t0
                            sleep_time = self.frame_delay - elapsed
                            if sleep_time > 0:
                                await asyncio.sleep(sleep_time)

            except (websockets.exceptions.ConnectionClosed, ConnectionRefusedError, OSError) as e:
                logger.warning("Connection lost: {}. Reconnecting in {:.0f}s...", e, retry_delay)
                await asyncio.sleep(retry_delay)
                retry_delay = min(retry_delay * 2, max_retry)
            except Exception:
                logger.exception("Unexpected error in stream loop")
                await asyncio.sleep(retry_delay)
                retry_delay = min(retry_delay * 2, max_retry)

    def disconnect(self) -> None:
        """Release the camera resource."""
        if self._cap is not None:
            self._cap.release()
            logger.info("Camera released")


def main() -> None:
    """CLI entry point for camera client."""
    import argparse

    parser = argparse.ArgumentParser(description="APEX-V5 Camera Client")
    parser.add_argument("--source", type=str, default=None, help="RTSP URL or device index")
    parser.add_argument("--lot", type=str, default="LotA", help="Lot identifier")
    parser.add_argument("--ws-url", type=str, default="ws://localhost:8000/ws/infer", help="WebSocket server URL")
    parser.add_argument("--fps", type=int, default=None, help="FPS limit")
    args = parser.parse_args()

    client = CameraClient(
        source=args.source,
        lot=args.lot,
        ws_url=args.ws_url,
        fps_limit=args.fps,
    )
    try:
        client.connect()
        asyncio.run(client.stream_to_websocket())
    except KeyboardInterrupt:
        logger.info("Camera client stopped by user")
    finally:
        client.disconnect()


if __name__ == "__main__":
    main()
