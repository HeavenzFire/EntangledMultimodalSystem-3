"""Privacy-first hybrid voice orchestration for the Unified Field.

Audio and transcript data are passed to providers in-memory only. The event
ledger receives metadata, never raw audio or transcript text.
"""
from __future__ import annotations

import asyncio
import inspect
import ipaddress
import json
import urllib.error
import urllib.request
import uuid
from urllib.parse import urlsplit
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional, Protocol, Tuple


class VoiceError(RuntimeError):
    """Base class for safe, actionable voice failures."""


class VoiceUnavailable(VoiceError):
    """No provider is available under the selected routing policy."""


class VoiceInputError(VoiceError):
    """Audio or text input failed validation."""


class VoiceProvider(Protocol):
    """Provider contract implemented by local or explicitly enabled online nodes."""

    name: str

    async def transcribe(self, audio: bytes, mime_type: str, language: str) -> str:
        ...

    async def synthesize(self, text: str, language: str, voice: str) -> bytes:
        ...


EventSink = Callable[[Dict[str, Any]], Any]
_ALLOWED_AUDIO_TYPES = frozenset({
    "audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp3",
    "audio/ogg", "audio/webm", "audio/flac", "audio/mp4",
})
_DEFAULT_MAX_AUDIO_BYTES = 20 * 1024 * 1024
_DEFAULT_MAX_TEXT_CHARS = 8_000


class OpenAICompatibleVoiceProvider:
    """In-memory adapter for OpenAI-compatible STT/TTS HTTP endpoints.

    A loopback HTTP endpoint is accepted for local/offline engines. Non-loopback
    endpoints must use HTTPS. The caller chooses the endpoint and owns secrets.
    """

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        stt_model: str,
        tts_model: str,
        api_key: Optional[str] = None,
        transcription_path: str = "/v1/audio/transcriptions",
        speech_path: str = "/v1/audio/speech",
        timeout_seconds: float = 45.0,
        response_format: str = "wav",
    ) -> None:
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("base_url must be an absolute HTTP(S) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("base_url must not contain credentials, query, or fragment")
        if parsed.scheme == "http":
            host = parsed.hostname.lower()
            is_loopback = host == "localhost"
            try:
                is_loopback = is_loopback or ipaddress.ip_address(host).is_loopback
            except ValueError:
                pass
            if not is_loopback:
                raise ValueError("non-loopback voice endpoints must use HTTPS")
        if not stt_model or not tts_model or timeout_seconds <= 0:
            raise ValueError("model names and positive timeout are required")
        if not transcription_path.startswith("/") or not speech_path.startswith("/"):
            raise ValueError("endpoint paths must be absolute paths")
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.stt_model = stt_model
        self.tts_model = tts_model
        self.api_key = api_key
        self.transcription_path = transcription_path
        self.speech_path = speech_path
        self.timeout_seconds = timeout_seconds
        self.response_format = response_format

    def _post(self, path: str, body: bytes, content_type: str) -> bytes:
        headers = {"Content-Type": content_type, "Accept": "application/json, audio/*"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        request = urllib.request.Request(
            self.base_url + path, data=body, headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            raise VoiceError("voice provider returned HTTP %s" % exc.code) from None
        except (urllib.error.URLError, OSError):
            raise VoiceError("voice provider connection failed") from None

    async def transcribe(self, audio: bytes, mime_type: str, language: str) -> str:
        boundary = "hfvoice" + uuid.uuid4().hex
        chunks = []

        def field(name: str, value: str) -> None:
            chunks.extend([
                ("--" + boundary + "\r\n").encode("ascii"),
                ('Content-Disposition: form-data; name="%s"\r\n\r\n' % name).encode("utf-8"),
                value.encode("utf-8"), b"\r\n",
            ])

        field("model", self.stt_model)
        field("language", language)
        chunks.extend([
            ("--" + boundary + "\r\n").encode("ascii"),
            ('Content-Disposition: form-data; name="file"; filename="voice-input"\r\n').encode("ascii"),
            ("Content-Type: %s\r\n\r\n" % mime_type).encode("ascii"),
            audio, b"\r\n",
            ("--" + boundary + "--\r\n").encode("ascii"),
        ])
        raw = await asyncio.get_running_loop().run_in_executor(
            None, self._post, self.transcription_path, b"".join(chunks),
            "multipart/form-data; boundary=" + boundary,
        )
        try:
            result = json.loads(raw.decode("utf-8"))
            transcript = result.get("text")
        except (UnicodeDecodeError, ValueError, AttributeError):
            raise VoiceError("voice provider returned invalid transcription data") from None
        if not isinstance(transcript, str):
            raise VoiceError("voice provider response omitted transcription text")
        return transcript

    async def synthesize(self, text: str, language: str, voice: str) -> bytes:
        payload = json.dumps({
            "model": self.tts_model, "input": text, "voice": voice,
            "language": language, "response_format": self.response_format,
        }).encode("utf-8")
        return await asyncio.get_running_loop().run_in_executor(
            None, self._post, self.speech_path, payload, "application/json"
        )


class VoiceService:
    """Route voice tasks across local/offline and opt-in online providers.

    mode='local' never attempts network providers. mode='online' requires
    allow_remote=True. mode='auto' prefers local and uses online only when
    explicitly enabled. No implicit cloud fallback is possible.
    """

    def __init__(
        self,
        *,
        local_provider: Optional[VoiceProvider] = None,
        remote_provider: Optional[VoiceProvider] = None,
        mode: str = "auto",
        allow_remote: bool = False,
        language: str = "en",
        voice: str = "default",
        event_sink: Optional[EventSink] = None,
        max_audio_bytes: int = _DEFAULT_MAX_AUDIO_BYTES,
        max_text_chars: int = _DEFAULT_MAX_TEXT_CHARS,
    ) -> None:
        if mode not in {"local", "online", "auto"}:
            raise ValueError("mode must be 'local', 'online', or 'auto'")
        if max_audio_bytes <= 0 or max_text_chars <= 0:
            raise ValueError("input limits must be positive")
        if mode == "online" and not allow_remote:
            raise ValueError("online mode requires allow_remote=True")
        self.local_provider = local_provider
        self.remote_provider = remote_provider
        self.mode = mode
        self.allow_remote = allow_remote
        self.language = language
        self.voice = voice
        self.event_sink = event_sink
        self.max_audio_bytes = max_audio_bytes
        self.max_text_chars = max_text_chars

    def _provider(self) -> Tuple[VoiceProvider, str]:
        if self.mode == "local":
            if self.local_provider is None:
                raise VoiceUnavailable("local voice provider is not configured")
            return self.local_provider, "local"
        if self.mode == "online":
            if not self.allow_remote or self.remote_provider is None:
                raise VoiceUnavailable("online voice provider is not available")
            return self.remote_provider, "online"
        if self.local_provider is not None:
            return self.local_provider, "local"
        if self.allow_remote and self.remote_provider is not None:
            return self.remote_provider, "online"
        raise VoiceUnavailable("no provider available under current privacy policy")

    async def _emit(self, event_type: str, payload: Dict[str, Any]) -> None:
        if self.event_sink is None:
            return
        event = {
            "schema": "heavenzfire.event.v1",
            "event_id": str(uuid.uuid4()),
            "event_type": event_type,
            "occurred_at": datetime.now(timezone.utc).isoformat(),
            "component": "voice",
            "payload": payload,
        }
        result = self.event_sink(event)
        if inspect.isawaitable(result):
            await result

    async def transcribe(
        self, audio: bytes, mime_type: str, language: Optional[str] = None
    ) -> str:
        if not isinstance(audio, bytes) or not audio:
            raise VoiceInputError("audio must be non-empty bytes")
        if len(audio) > self.max_audio_bytes:
            raise VoiceInputError("audio exceeds configured size limit")
        normalized_type = (mime_type or "").split(";", 1)[0].strip().lower()
        if normalized_type not in _ALLOWED_AUDIO_TYPES:
            raise VoiceInputError("unsupported audio media type")
        provider, route = self._provider()
        try:
            transcript = await provider.transcribe(
                audio, normalized_type, language or self.language
            )
            if not isinstance(transcript, str) or not transcript.strip():
                raise VoiceError("provider returned an empty transcript")
            if len(transcript) > self.max_text_chars:
                raise VoiceError("transcript exceeds configured text limit")
            await self._emit("voice.transcription.completed", {
                "provider": provider.name, "route": route,
                "language": language or self.language,
                "audio_bytes": len(audio), "transcript_chars": len(transcript),
                "content_retained": False,
            })
            return transcript
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._emit("voice.operation.failed", {
                "operation": "transcribe", "provider": provider.name,
                "route": route, "error_type": type(exc).__name__,
            })
            raise

    async def speak(
        self, text: str, language: Optional[str] = None,
        voice: Optional[str] = None,
    ) -> bytes:
        if not isinstance(text, str) or not text.strip():
            raise VoiceInputError("speech text must be non-empty")
        if len(text) > self.max_text_chars:
            raise VoiceInputError("speech text exceeds configured size limit")
        provider, route = self._provider()
        try:
            audio = await provider.synthesize(
                text, language or self.language, voice or self.voice
            )
            if not isinstance(audio, bytes) or not audio:
                raise VoiceError("provider returned empty or invalid audio")
            if len(audio) > self.max_audio_bytes:
                raise VoiceError("synthesized audio exceeds configured size limit")
            await self._emit("voice.synthesis.completed", {
                "provider": provider.name, "route": route,
                "language": language or self.language,
                "voice": voice or self.voice, "text_chars": len(text),
                "audio_bytes": len(audio), "content_retained": False,
            })
            return audio
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._emit("voice.operation.failed", {
                "operation": "synthesize", "provider": provider.name,
                "route": route, "error_type": type(exc).__name__,
            })
            raise

    def status(self) -> Dict[str, Any]:
        """Return safe capability metadata; never includes credentials or content."""
        if self.mode == "local":
            default_route = "local" if self.local_provider is not None else "unavailable"
        elif self.mode == "online":
            default_route = "online" if self.allow_remote and self.remote_provider is not None else "unavailable"
        elif self.local_provider is not None:
            default_route = "local"
        elif self.allow_remote and self.remote_provider is not None:
            default_route = "online"
        else:
            default_route = "unavailable"
        return {
            "component": "voice",
            "mode": self.mode,
            "local_available": self.local_provider is not None,
            "remote_available": self.remote_provider is not None and self.allow_remote,
            "remote_enabled": self.allow_remote,
            "default_route": default_route,
            "audio_persistence": False,
            "transcript_persistence": False,
            "event_schema": "heavenzfire.event.v1",
        }
