"""Single-slot 8 GB VRAM GPU orchestrator for local Ollama Chat + Vision + Embed models.

WHY: An 8 GB GPU (e.g. RTX 5060) can keep a tiny embedding model (~0.3 GB) pinned
alongside ONE active 4-8B model (~5.2 GB Chat OR ~4-5 GB Vision), but loading both
simultaneously forces CPU offload or OOM thrashing. GPUModelManager enforces strict
single-slot mutual exclusion with explicit `keep_alive: 0` eviction only on model
switches, warm residency windows to prevent rapid thrashing, and non-blocking Tab-1
Chat prewarming.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Literal

import httpx

from src.config import Settings

logger = logging.getLogger(__name__)

GPUState = Literal["idle", "chat", "vision", "switching"]
HttpPostFn = Callable[[str, dict[str, Any], float], dict[str, Any]]


def _default_http_post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        return resp.json() if resp.content else {}


class GPUModelManager:
    """Thread-safe single-slot VRAM coordinator for Ollama Chat and Vision models."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_post: HttpPostFn | None = None,
    ) -> None:
        self.settings = settings
        self._has_custom_http_post = http_post is not None
        self._http_post: HttpPostFn = http_post or _default_http_post

        # Single-slot GPU execution mutex; RLock allows nested re-entry on same thread.
        self._gpu_lock = threading.RLock()
        # Lightweight telemetry lock so status/queue reads never stall behind active GPU work.
        self._state_lock = threading.Lock()

        self.state: GPUState = "idle"
        self.loaded_model: str = (
            settings.effective_model if settings.llm_provider == "fake" else ""
        )
        self.queued_count: int = 0
        self.progress_done: int = 0
        self.progress_total: int = 0
        self.active_doc_id: str = ""
        self.active_doc_title: str = ""
        self.last_switch_ms: float = 0.0
        self._prewarming: bool = False

    def _safe_post(self, url: str, payload: dict[str, Any], timeout: float = 15.0) -> bool:
        try:
            self._http_post(url, payload, timeout)
            return True
        except Exception as exc:
            logger.debug("Ollama GPU control request failed (%s): %s", url, exc)
            return False

    def _unload_ollama_model(self, model_name: str) -> bool:
        """Explicitly evict a loaded Ollama model from VRAM (`keep_alive: 0`)."""
        clean_name = model_name.strip()
        if not clean_name:
            return False
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"
        payload: dict[str, Any] = {
            "model": clean_name,
            "messages": [],
            "keep_alive": 0,
        }
        return self._safe_post(url, payload, timeout=15.0)

    @contextmanager
    def acquire_chat(self) -> Iterator[None]:
        """Acquire the GPU slot for Chat inference, evicting Vision first if resident."""
        with self._gpu_lock:
            chat_model = self.settings.effective_model
            vision_model = self.settings.ollama_vision_model
            with self._state_lock:
                prev_loaded = self.loaded_model
                needs_unload = (
                    self.settings.llm_provider == "ollama"
                    and prev_loaded == vision_model
                    and vision_model != chat_model
                )
                if needs_unload:
                    self.state = "switching"

            if needs_unload:
                t0 = time.perf_counter()
                self._unload_ollama_model(vision_model)
                switch_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                with self._state_lock:
                    self.last_switch_ms = switch_ms

            with self._state_lock:
                self.state = "chat"
                self.loaded_model = chat_model

            try:
                yield
            finally:
                # Keep Chat model warm in VRAM for `ollama_chat_keep_alive` (10m).
                with self._state_lock:
                    self.loaded_model = chat_model
                    self.state = "idle"

    @contextmanager
    def acquire_vision(self, batch_total: int = 1) -> Iterator[None]:
        """Acquire the GPU slot for a Vision batch, evicting Chat first to free 8 GB VRAM."""
        with self._gpu_lock:
            chat_model = self.settings.effective_model
            vision_model = self.settings.ollama_vision_model
            with self._state_lock:
                prev_loaded = self.loaded_model
                self.state = "switching"
                self.progress_done = 0
                self.progress_total = max(0, int(batch_total))
                self.active_doc_id = ""
                self.active_doc_title = ""

            should_unload_chat = (
                bool(chat_model)
                and chat_model != vision_model
                and prev_loaded != vision_model
                and (
                    self.settings.llm_provider == "ollama"
                    or (prev_loaded == chat_model and self._has_custom_http_post)
                )
            )
            if should_unload_chat:
                t0 = time.perf_counter()
                self._unload_ollama_model(chat_model)
                switch_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                with self._state_lock:
                    self.last_switch_ms = switch_ms

            with self._state_lock:
                self.state = "vision"
                self.loaded_model = vision_model

            try:
                yield
            finally:
                # Keep Vision warm for `ollama_vision_keep_alive` (90s) for follow-up drops.
                with self._state_lock:
                    self.active_doc_id = ""
                    self.active_doc_title = ""
                    self.state = "idle"

    def update_vision_progress(
        self,
        done: int,
        total: int,
        *,
        active_doc_id: str = "",
        active_doc_title: str = "",
    ) -> None:
        """Update batch Vision progress telemetry without touching the GPU execution lock."""
        with self._state_lock:
            self.progress_done = max(0, int(done))
            self.progress_total = max(0, int(total))
            self.active_doc_id = active_doc_id
            self.active_doc_title = active_doc_title

    def set_queued_count(self, n: int) -> None:
        """Update the count of queued Vision ingestion jobs awaiting GPU execution."""
        with self._state_lock:
            self.queued_count = max(0, int(n))

    def prewarm_chat(self) -> dict[str, Any]:
        """Trigger a non-blocking background Chat warm-up when idle and Vision queue is empty."""
        with self._state_lock:
            if self.settings.llm_provider != "ollama":
                return {
                    "triggered": False,
                    "reason": "provider_not_ollama",
                    "status": self._status_unlocked(),
                }
            if self._prewarming:
                return {
                    "triggered": False,
                    "reason": "already_prewarming",
                    "status": self._status_unlocked(),
                }
            if self.queued_count > 0:
                return {
                    "triggered": False,
                    "reason": "vision_queue_non_empty",
                    "status": self._status_unlocked(),
                }
            if self.state != "idle":
                return {
                    "triggered": False,
                    "reason": f"gpu_busy:{self.state}",
                    "status": self._status_unlocked(),
                }
            if self.loaded_model == self.settings.effective_model:
                return {
                    "triggered": False,
                    "reason": "chat_already_warm",
                    "status": self._status_unlocked(),
                }
            self._prewarming = True
            snapshot = self._status_unlocked()

        worker = threading.Thread(
            target=self._run_prewarm_chat,
            name="gpu-prewarm-chat",
            daemon=True,
        )
        worker.start()
        return {
            "triggered": True,
            "reason": "prewarm_started",
            "status": snapshot,
        }

    def _run_prewarm_chat(self) -> None:
        # Non-blocking try-acquire guarantees prewarm NEVER blocks a real incoming job.
        if not self._gpu_lock.acquire(blocking=False):
            with self._state_lock:
                self._prewarming = False
            return

        try:
            with self._state_lock:
                if (
                    self.queued_count > 0
                    or self.loaded_model == self.settings.effective_model
                ):
                    return
                chat_model = self.settings.effective_model
                vision_model = self.settings.ollama_vision_model
                prev_loaded = self.loaded_model
                self.state = "switching"

            t0 = time.perf_counter()
            if prev_loaded == vision_model and vision_model != chat_model:
                self._unload_ollama_model(vision_model)

            url = f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"
            payload: dict[str, Any] = {
                "model": chat_model,
                "messages": [],
                "keep_alive": self.settings.ollama_chat_keep_alive,
            }
            warmed = self._safe_post(url, payload, timeout=60.0)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            with self._state_lock:
                self.last_switch_ms = elapsed_ms
                if warmed:
                    self.loaded_model = chat_model
                elif prev_loaded == vision_model:
                    self.loaded_model = ""
                self.state = "idle"
        finally:
            with self._state_lock:
                if self.state == "switching":
                    self.state = "idle"
                self._prewarming = False
            self._gpu_lock.release()

    def _status_unlocked(self) -> dict[str, Any]:
        return {
            "provider": self.settings.llm_provider,
            "state": self.state,
            "loaded_model": self.loaded_model,
            "chat_model": self.settings.effective_model,
            "vision_model": self.settings.ollama_vision_model,
            "embed_model": self.settings.effective_embedding_model,
            "queued_count": self.queued_count,
            "progress_done": self.progress_done,
            "progress_total": self.progress_total,
            "active_doc_id": self.active_doc_id,
            "active_doc_title": self.active_doc_title,
            "last_switch_ms": self.last_switch_ms,
            "keep_alive": {
                "embed": self.settings.ollama_embed_keep_alive,
                "chat": self.settings.ollama_chat_keep_alive,
                "vision": self.settings.ollama_vision_keep_alive,
            },
        }

    def status(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of GPU slot residency and Vision progress."""
        with self._state_lock:
            return self._status_unlocked()
