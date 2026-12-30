"""Pandora Qwen3-1.7B on-device PNPU LanguageModel SDK."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import json
import os
import time
from pathlib import Path
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Optional

from ._native import (
    AuthorizationError,
    BackendError,
    BusyError,
    ClosedError,
    InputError,
    InternalError,
    Qwen3Error,
    ResourceError,
    UnsupportedFeatureError,
    get_lib,
    last_error,
    raise_for_status,
    take_string,
)
from ._runtime import CpuOptions, PnpuOptions, Runtime, RuntimeNativeError

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "LanguageModel",
    "DynamicCache",
    "GenerationResult",
    "GenerationUpdate",
    "TokenCount",
    "Runtime",
    "CpuOptions",
    "PnpuOptions",
    "RuntimeNativeError",
    "Qwen3Error",
    "InputError",
    "UnsupportedFeatureError",
    "BusyError",
    "ClosedError",
    "ResourceError",
    "AuthorizationError",
    "BackendError",
    "InternalError",
]


@dataclass(frozen=True)
class GenerationResult:
    text: str
    thinking: str
    audio: None
    finish_reason: str
    statistics: dict[str, Any]
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class GenerationUpdate:
    delta: str
    thinking_delta: str
    audio_delta: None
    text: str
    thinking: str
    finish_reason: Optional[str]
    tool_call_deltas: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class TokenCount(Mapping[str, Any]):
    fits: bool
    input_tokens: int
    cached_tokens: int
    new_prefill_tokens: int
    context_capacity: int
    context_usable_tokens: int
    reserved_output_tokens: int

    _FIELDS = (
        "fits",
        "input_tokens",
        "cached_tokens",
        "new_prefill_tokens",
        "context_capacity",
        "context_usable_tokens",
        "reserved_output_tokens",
    )

    def __getitem__(self, key: str) -> Any:
        if key in self._FIELDS:
            return getattr(self, key)
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._FIELDS)

    def __len__(self) -> int:
        return len(self._FIELDS)


class DynamicCache:
    """Cross-turn KV cache bound to a LanguageModel instance."""

    def __init__(self) -> None:
        self._model: Optional[LanguageModel] = None
        self._handle: Optional[ctypes.c_void_p] = None
        self._closed: bool = False
        self._pid: int = os.getpid()

    def _bind(self, model: LanguageModel) -> ctypes.c_void_p:
        if self._closed:
            raise ClosedError("DynamicCache is closed")
        if os.getpid() != self._pid:
            raise InputError("DynamicCache cannot be used across fork()")
        if self._model is not None and self._model is not model:
            raise InputError("DynamicCache is bound to a different LanguageModel instance")
        if model._closed or model._handle is None:
            raise ClosedError("LanguageModel is closed")
        if self._handle is None:
            lib = get_lib()
            out = ctypes.c_void_p()
            st = lib.pandora_qwen3_1_7b_cache_create(model._handle, ctypes.byref(out))
            raise_for_status(st, last_error(lib))
            self._model = model
            self._handle = out
        return self._handle

    def query(self) -> dict[str, Any]:
        if self._closed:
            raise ClosedError("DynamicCache is closed")
        if self._handle is None:
            return {
                "turns": 0,
                "logical_history_tokens": 0,
                "system_tokens": 0,
                "turn_tokens": [],
                "context_capacity": 0,
                "context_usable_tokens": 0,
                "remaining_tokens": 0,
                "valid": True,
            }
        lib = get_lib()
        out = ctypes.c_void_p()
        st = lib.pandora_qwen3_1_7b_cache_query_json(self._handle, ctypes.byref(out))
        raise_for_status(st, last_error(lib))
        raw = take_string(lib, out)
        return json.loads(raw or "{}")

    def reset(self) -> None:
        if self._closed:
            raise ClosedError("DynamicCache is closed")
        if self._handle is None:
            return
        lib = get_lib()
        st = lib.pandora_qwen3_1_7b_cache_reset(self._handle)
        raise_for_status(st, last_error(lib))

    def save(self, path: str | Path) -> dict[str, Any]:
        if self._closed:
            raise ClosedError("DynamicCache is closed")
        if self._handle is None:
            raise InputError("cannot save an empty unbound DynamicCache")
        out_path = Path(path)
        t0 = time.monotonic()
        lib = get_lib()
        st = lib.pandora_qwen3_1_7b_cache_save(self._handle, os.fspath(out_path).encode("utf-8"))
        raise_for_status(st, last_error(lib))
        save_ms = round((time.monotonic() - t0) * 1000.0, 2)
        total_bytes = 0
        if out_path.is_dir():
            for entry in out_path.rglob("*"):
                if entry.is_file():
                    total_bytes += entry.stat().st_size
        elif out_path.is_file():
            total_bytes = out_path.stat().st_size
        return {"path": os.fspath(out_path), "save_ms": save_ms, "total_bytes": total_bytes}

    @classmethod
    def load(cls, path: str | Path, model: LanguageModel) -> DynamicCache:
        if not isinstance(model, LanguageModel):
            raise InputError("model must be a LanguageModel instance")
        if model._closed or model._handle is None:
            raise ClosedError("LanguageModel is closed")
        lib = get_lib()
        out = ctypes.c_void_p()
        st = lib.pandora_qwen3_1_7b_cache_load(
            model._handle, os.fspath(path).encode("utf-8"), ctypes.byref(out)
        )
        raise_for_status(st, last_error(lib))
        cache = cls()
        cache._model = model
        cache._handle = out
        return cache

    def rebuild(
        self,
        *,
        system: Optional[str] = None,
        retain_from_turn: int = 0,
    ) -> DynamicCache:
        if self._closed:
            raise ClosedError("DynamicCache is closed")
        if self._handle is None:
            raise InputError("cannot rebuild an empty unbound DynamicCache")
        if isinstance(retain_from_turn, bool) or not isinstance(retain_from_turn, int):
            raise InputError("retain_from_turn must be an integer >= 0")
        payload = json.dumps({"system": system, "retain_from_turn": retain_from_turn}).encode(
            "utf-8"
        )
        lib = get_lib()
        st = lib.pandora_qwen3_1_7b_cache_rebuild_json(self._handle, payload)
        raise_for_status(st, last_error(lib))
        return self

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        handle = self._handle
        self._handle = None
        self._model = None
        if handle is not None:
            lib = get_lib()
            lib.pandora_qwen3_1_7b_cache_close(handle)

    def __enter__(self) -> DynamicCache:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _normalize_tool_calls(raw: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in raw or []:
        if not isinstance(item, Mapping):
            continue
        if "function" in item and isinstance(item["function"], Mapping):
            fn = item["function"]
            out.append({
                "id": str(item.get("id", "")),
                "name": str(fn.get("name", "")),
                "arguments": str(fn.get("arguments", "")),
            })
        else:
            out.append({
                "id": str(item.get("id", "")),
                "name": str(item.get("name", "")),
                "arguments": str(item.get("arguments", "")),
            })
    return out


class _GenerationStream:
    """Context-managed streaming iterator returned by LanguageModel.generate_stream."""

    def __init__(
        self,
        handle: ctypes.c_void_p,
        model: Optional[LanguageModel] = None,
        cache: Optional[DynamicCache] = None,
    ) -> None:
        self._handle: Optional[ctypes.c_void_p] = handle
        self._model_ref: Optional[LanguageModel] = model
        self._cache_ref: Optional[DynamicCache] = cache
        self._closed: bool = False
        self._result: Optional[GenerationResult] = None

    @property
    def result(self) -> Optional[GenerationResult]:
        return self._result

    def __iter__(self) -> Iterator[GenerationUpdate]:
        if self._closed or self._handle is None:
            raise ClosedError("stream is closed")
        lib = get_lib()
        while True:
            out = ctypes.c_void_p()
            st = lib.pandora_qwen3_1_7b_stream_next_json(self._handle, ctypes.byref(out))
            raise_for_status(st, last_error(lib))
            raw = take_string(lib, out)
            if raw is None:
                break
            evt = json.loads(raw)
            if evt.get("final"):
                res_d = evt["result"]
                self._result = GenerationResult(
                    text=res_d.get("text", ""),
                    thinking=res_d.get("thinking", ""),
                    audio=None,
                    finish_reason=res_d.get("finish_reason", "stop"),
                    statistics=dict(res_d.get("statistics", {})),
                    tool_calls=_normalize_tool_calls(res_d.get("tool_calls")),
                )
                yield GenerationUpdate(
                    delta="",
                    thinking_delta="",
                    audio_delta=None,
                    text=self._result.text,
                    thinking=self._result.thinking,
                    finish_reason=self._result.finish_reason,
                    tool_call_deltas=[],
                )
            else:
                yield GenerationUpdate(
                    delta=evt.get("delta", ""),
                    thinking_delta=evt.get("thinking_delta", ""),
                    audio_delta=None,
                    text=evt.get("text", ""),
                    thinking=evt.get("thinking", ""),
                    finish_reason=None,
                    tool_call_deltas=list(evt.get("tool_call_deltas") or []),
                )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        handle = self._handle
        self._handle = None
        try:
            if handle is not None:
                lib = get_lib()
                lib.pandora_qwen3_1_7b_stream_close(handle)
        finally:
            self._cache_ref = None
            self._model_ref = None

    def __enter__(self) -> _GenerationStream:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _extract_runtime_handle(runtime: Optional[Runtime]) -> ctypes.c_void_p:
    if runtime is None:
        return ctypes.c_void_p(0)
    if not isinstance(runtime, Runtime):
        raise InputError("runtime must be a Runtime instance or None")
    raw = getattr(runtime, "_handle", None)
    if raw is None:
        raise ClosedError("Runtime is closed")
    if isinstance(raw, ctypes.c_void_p):
        return raw
    return ctypes.c_void_p(int(raw))


def _build_request_payload(
    messages: Sequence[Mapping[str, Any]],
    *,
    max_new_tokens: Optional[int] = None,
    do_sample: Optional[bool] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    repetition_penalty: Optional[float] = None,
    presence_penalty: Optional[float] = None,
    frequency_penalty: Optional[float] = None,
    seed: Optional[int] = None,
    prefill_error_threshold: Optional[int] = None,
    thinking: bool = False,
    return_audio: bool = False,
    tools: Optional[Sequence[Mapping[str, Any]]] = None,
    tool_choice: Optional[Any] = None,
    parallel_tool_calls: Optional[bool] = None,
    response_format: Optional[Mapping[str, Any]] = None,
) -> bytes:
    if not isinstance(messages, (list, tuple)):
        raise InputError("messages must be a non-empty list of message dicts")
    payload: dict[str, Any] = {
        "messages": list(messages),
        "thinking": thinking,
        "return_audio": return_audio,
    }
    if max_new_tokens is not None:
        payload["max_new_tokens"] = max_new_tokens
    if do_sample is not None:
        payload["do_sample"] = do_sample
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None:
        payload["top_k"] = top_k
    if repetition_penalty is not None:
        payload["repetition_penalty"] = repetition_penalty
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
    if frequency_penalty is not None:
        payload["frequency_penalty"] = frequency_penalty
    if seed is not None:
        payload["seed"] = seed
    if prefill_error_threshold is not None:
        payload["prefill_error_threshold"] = prefill_error_threshold
    if tools is not None:
        payload["tools"] = list(tools) if isinstance(tools, (list, tuple)) else tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice
    if parallel_tool_calls is not None:
        payload["parallel_tool_calls"] = parallel_tool_calls
    if response_format is not None:
        payload["response_format"] = (
            dict(response_format) if isinstance(response_format, Mapping) else response_format
        )
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


class LanguageModel:
    """Qwen3-1.7B on-device PNPU language model."""

    def __init__(
        self,
        handle: ctypes.c_void_p,
        runtime_ref: Optional[Runtime],
        max_concurrency: int,
    ) -> None:
        self._handle: Optional[ctypes.c_void_p] = handle
        self._runtime_ref: Optional[Runtime] = runtime_ref
        self._max_concurrency: int = max_concurrency
        self._closed: bool = False
        self._pid: int = os.getpid()

    @classmethod
    def from_pretrained(
        cls,
        model_file: str | Path,
        *,
        context_length: str | int = "auto",
        kv_cache_type: str = "auto",
        runtime: Optional[Runtime] = None,
        max_concurrency: int = 1,
        async_init: bool = True,
        load_threads: int = 3,
    ) -> LanguageModel:
        if not isinstance(model_file, (str, os.PathLike)) or not os.fspath(model_file):
            raise InputError(
                "model_file must be a non-empty path to an encrypted .pnpu model file "
                "(e.g. models/targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu)"
            )

        if runtime is not None:
            if not isinstance(runtime, Runtime):
                raise InputError("runtime must be a Runtime instance or None")
            rt_kind = getattr(runtime, "_backend_kind", None)
            if rt_kind == "qnn":
                raise UnsupportedFeatureError(
                    "QnnOptions is not supported by this PNPU SDK; pass PnpuOptions or default Runtime()"
                )

        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency <= 0:
            raise InputError("max_concurrency must be a positive integer")
        if not isinstance(async_init, bool):
            raise InputError("async_init must be a bool")
        if isinstance(load_threads, bool) or not isinstance(load_threads, int) or not (1 <= load_threads <= 32):
            raise InputError("load_threads must be an integer in [1, 32]")
        if context_length != "auto":
            if isinstance(context_length, bool) or not isinstance(context_length, int) or not (
                512 <= context_length <= 131072
            ):
                raise InputError('context_length must be "auto" or an integer >= 512')
        if not isinstance(kv_cache_type, str) or kv_cache_type not in ("auto", "q8_0", "f16"):
            raise InputError('kv_cache_type must be "auto", "q8_0", or "f16"')

        opts_dict: dict[str, Any] = {
            "model_file": os.fspath(model_file),
            "context_length": context_length,
            "kv_cache_type": kv_cache_type,
            "max_concurrency": max_concurrency,
            "async_init": async_init,
            "load_threads": load_threads,
        }

        rt_handle = _extract_runtime_handle(runtime)
        lib = get_lib()
        out = ctypes.c_void_p()
        opts = json.dumps(opts_dict).encode("utf-8")
        st = lib.pandora_qwen3_1_7b_model_open_json(
            None,
            rt_handle,
            opts,
            ctypes.byref(out),
        )
        raise_for_status(st, last_error(lib))
        return cls(out, runtime, max_concurrency)

    def _require_open(self) -> ctypes.c_void_p:
        if self._closed or self._handle is None:
            raise ClosedError("LanguageModel is closed")
        if os.getpid() != self._pid:
            raise InputError("LanguageModel cannot be used across fork()")
        return self._handle

    def _validate_prefill_error_threshold(self, value: Optional[int]) -> None:
        if value is None:
            return
        if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value <= 99):
            raise InputError("prefill_error_threshold must be an integer in [0, 99]")

    @property
    def max_concurrency(self) -> int:
        return self._max_concurrency

    @property
    def capabilities(self) -> dict[str, Any]:
        handle = self._require_open()
        lib = get_lib()
        out = ctypes.c_void_p()
        st = lib.pandora_qwen3_1_7b_model_capabilities_json(handle, ctypes.byref(out))
        raise_for_status(st, last_error(lib))
        return json.loads(take_string(lib, out) or "{}")

    def count_tokens(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        thinking: bool = False,
        return_audio: bool = False,
        past_key_values: Optional[DynamicCache] = None,
        max_new_tokens: Optional[int] = None,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        parallel_tool_calls: Optional[bool] = None,
        response_format: Optional[Mapping[str, Any]] = None,
    ) -> TokenCount:
        handle = self._require_open()
        cache_handle = ctypes.c_void_p(0)
        if past_key_values is not None:
            if not isinstance(past_key_values, DynamicCache):
                raise InputError("past_key_values must be a DynamicCache or None")
            cache_handle = past_key_values._bind(self)
        payload = _build_request_payload(
            messages,
            max_new_tokens=max_new_tokens,
            thinking=thinking,
            return_audio=return_audio,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            response_format=response_format,
        )
        lib = get_lib()
        out = ctypes.c_void_p()
        st = lib.pandora_qwen3_1_7b_model_count_tokens_json(
            handle, payload, cache_handle, ctypes.byref(out)
        )
        raise_for_status(st, last_error(lib))
        data = json.loads(take_string(lib, out) or "{}")
        return TokenCount(
            fits=bool(data["fits"]),
            input_tokens=int(data["input_tokens"]),
            cached_tokens=int(data["cached_tokens"]),
            new_prefill_tokens=int(data["new_prefill_tokens"]),
            context_capacity=int(data["context_capacity"]),
            context_usable_tokens=int(data["context_usable_tokens"]),
            reserved_output_tokens=int(data["reserved_output_tokens"]),
        )

    def generate(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_new_tokens: Optional[int] = None,
        do_sample: Optional[bool] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        seed: Optional[int] = None,
        prefill_error_threshold: Optional[int] = None,
        thinking: bool = False,
        return_audio: bool = False,
        past_key_values: Optional[DynamicCache] = None,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        parallel_tool_calls: Optional[bool] = None,
        response_format: Optional[Mapping[str, Any]] = None,
    ) -> GenerationResult:
        handle = self._require_open()
        self._validate_prefill_error_threshold(prefill_error_threshold)
        cache_handle = ctypes.c_void_p(0)
        if past_key_values is not None:
            if not isinstance(past_key_values, DynamicCache):
                raise InputError("past_key_values must be a DynamicCache or None")
            cache_handle = past_key_values._bind(self)
        payload = _build_request_payload(
            messages,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            seed=seed,
            prefill_error_threshold=prefill_error_threshold,
            thinking=thinking,
            return_audio=return_audio,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            response_format=response_format,
        )
        lib = get_lib()
        out = ctypes.c_void_p()
        st = lib.pandora_qwen3_1_7b_generate_json(
            handle, payload, cache_handle, ctypes.byref(out)
        )
        raise_for_status(st, last_error(lib))
        data = json.loads(take_string(lib, out) or "{}")
        return GenerationResult(
            text=data.get("text", ""),
            thinking=data.get("thinking", ""),
            audio=None,
            finish_reason=data.get("finish_reason", "stop"),
            statistics=dict(data.get("statistics", {})),
            tool_calls=_normalize_tool_calls(data.get("tool_calls")),
        )

    def generate_stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_new_tokens: Optional[int] = None,
        do_sample: Optional[bool] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        seed: Optional[int] = None,
        prefill_error_threshold: Optional[int] = None,
        thinking: bool = False,
        return_audio: bool = False,
        past_key_values: Optional[DynamicCache] = None,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        parallel_tool_calls: Optional[bool] = None,
        response_format: Optional[Mapping[str, Any]] = None,
    ) -> _GenerationStream:
        handle = self._require_open()
        self._validate_prefill_error_threshold(prefill_error_threshold)
        cache_handle = ctypes.c_void_p(0)
        if past_key_values is not None:
            if not isinstance(past_key_values, DynamicCache):
                raise InputError("past_key_values must be a DynamicCache or None")
            cache_handle = past_key_values._bind(self)
        payload = _build_request_payload(
            messages,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            seed=seed,
            prefill_error_threshold=prefill_error_threshold,
            thinking=thinking,
            return_audio=return_audio,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            response_format=response_format,
        )
        lib = get_lib()
        out = ctypes.c_void_p()
        st = lib.pandora_qwen3_1_7b_stream_start_json(
            handle, payload, cache_handle, ctypes.byref(out)
        )
        raise_for_status(st, last_error(lib))
        return _GenerationStream(out, model=self, cache=past_key_values)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        handle = self._handle
        self._handle = None
        if handle is not None:
            lib = get_lib()
            lib.pandora_qwen3_1_7b_model_close(handle)
        self._runtime_ref = None

    def __enter__(self) -> LanguageModel:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
