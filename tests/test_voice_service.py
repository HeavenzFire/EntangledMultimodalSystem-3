import pytest

from src.voice import (
    OpenAICompatibleVoiceProvider, VoiceInputError, VoiceService, VoiceUnavailable
)


class FakeProvider:
    name = "fake-local"

    def __init__(self):
        self.calls = []

    async def transcribe(self, audio, mime_type, language):
        self.calls.append(("transcribe", audio, mime_type, language))
        return "help is needed"

    async def synthesize(self, text, language, voice):
        self.calls.append(("synthesize", text, language, voice))
        return b"RIFF-audio"


@pytest.mark.asyncio
async def test_local_route_never_uses_remote():
    local, remote = FakeProvider(), FakeProvider()
    service = VoiceService(local_provider=local, remote_provider=remote, mode="local",
                           allow_remote=True)
    assert await service.transcribe(b"wav", "audio/wav") == "help is needed"
    assert len(local.calls) == 1
    assert remote.calls == []


@pytest.mark.asyncio
async def test_auto_prefers_local_even_when_remote_enabled():
    local, remote = FakeProvider(), FakeProvider()
    service = VoiceService(local_provider=local, remote_provider=remote,
                           mode="auto", allow_remote=True)
    await service.speak("hello")
    assert local.calls[0][0] == "synthesize"
    assert remote.calls == []


@pytest.mark.asyncio
async def test_auto_uses_remote_only_when_explicitly_enabled():
    remote = FakeProvider()
    service = VoiceService(remote_provider=remote, mode="auto", allow_remote=True)
    assert await service.transcribe(b"wav", "audio/wav") == "help is needed"
    assert remote.calls[0][0] == "transcribe"


@pytest.mark.asyncio
async def test_no_implicit_remote_fallback():
    service = VoiceService(remote_provider=FakeProvider(), mode="auto",
                           allow_remote=False)
    with pytest.raises(VoiceUnavailable):
        await service.transcribe(b"wav", "audio/wav")


def test_online_mode_requires_explicit_opt_in():
    with pytest.raises(ValueError):
        VoiceService(remote_provider=FakeProvider(), mode="online")


@pytest.mark.asyncio
async def test_rejects_empty_oversize_and_unsupported_audio():
    service = VoiceService(local_provider=FakeProvider(), max_audio_bytes=3)
    with pytest.raises(VoiceInputError):
        await service.transcribe(b"", "audio/wav")
    with pytest.raises(VoiceInputError):
        await service.transcribe(b"1234", "audio/wav")
    with pytest.raises(VoiceInputError):
        await service.transcribe(b"x", "application/octet-stream")


@pytest.mark.asyncio
async def test_ledger_contains_metadata_not_audio_or_transcript():
    events = []
    service = VoiceService(local_provider=FakeProvider(), event_sink=events.append)
    await service.transcribe(b"private-audio", "audio/wav")
    event = events[0]
    assert event["schema"] == "heavenzfire.event.v1"
    assert event["event_type"] == "voice.transcription.completed"
    assert event["component"] == "voice"
    assert event["payload"]["content_retained"] is False
    assert "help is needed" not in repr(event)
    assert b"private-audio" not in repr(event).encode()


@pytest.mark.asyncio
async def test_synthesis_returns_audio_and_emits_metadata():
    events = []
    service = VoiceService(local_provider=FakeProvider(), event_sink=events.append)
    assert await service.speak("hello") == b"RIFF-audio"
    assert events[0]["event_type"] == "voice.synthesis.completed"
    assert "hello" not in repr(events[0])


def test_status_does_not_advertise_disabled_remote_provider():
    service = VoiceService(remote_provider=FakeProvider(), mode="auto")
    status = service.status()
    assert status["remote_available"] is False
    assert status["default_route"] == "unavailable"
    assert status["audio_persistence"] is False


def test_http_adapter_allows_loopback_and_requires_https_remotely():
    local = OpenAICompatibleVoiceProvider(
        name="local-whisper-piper", base_url="http://127.0.0.1:9000",
        stt_model="whisper", tts_model="piper",
    )
    assert local.base_url == "http://127.0.0.1:9000"
    with pytest.raises(ValueError):
        OpenAICompatibleVoiceProvider(
            name="unsafe", base_url="http://voice.example.com",
            stt_model="stt", tts_model="tts",
        )
    remote = OpenAICompatibleVoiceProvider(
        name="remote", base_url="https://voice.example.com",
        stt_model="stt", tts_model="tts", api_key="test-secret",
    )
    assert remote.base_url == "https://voice.example.com"


@pytest.mark.asyncio
async def test_http_adapter_posts_audio_in_memory_and_returns_transcript():
    provider = OpenAICompatibleVoiceProvider(
        name="mock-http", base_url="http://localhost:9000",
        stt_model="whisper", tts_model="piper",
    )
    captured = {}

    def fake_post(path, body, content_type):
        captured["path"] = path
        captured["body"] = body
        captured["content_type"] = content_type
        return b'{"text":"recognized words"}'

    provider._post = fake_post
    result = await provider.transcribe(b"sample-audio", "audio/wav", "en")
    assert result == "recognized words"
    assert captured["path"] == "/v1/audio/transcriptions"
    assert b"sample-audio" in captured["body"]
    assert "multipart/form-data" in captured["content_type"]


@pytest.mark.asyncio
async def test_synthesis_output_is_size_limited():
    service = VoiceService(local_provider=FakeProvider(), max_audio_bytes=3)
    with pytest.raises(Exception, match="synthesized audio exceeds"):
        await service.speak("hello")


def test_online_status_does_not_claim_local_default():
    service = VoiceService(local_provider=FakeProvider(),
                           remote_provider=FakeProvider(), mode="online",
                           allow_remote=True)
    assert service.status()["default_route"] == "online"
