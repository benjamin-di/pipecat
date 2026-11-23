#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for user-audio and interruption handling in GrokRealtimeLLMService."""

import asyncio
import base64
from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    TextFrame,
    TTSAudioRawFrame,
)
from pipecat.services.xai.realtime import events
from pipecat.services.xai.realtime.events import (
    AudioConfiguration,
    AudioOutput,
    PCMAudioFormat,
    SessionProperties,
    TurnDetection,
)
from pipecat.services.xai.realtime.llm import GrokRealtimeLLMService
from pipecat.tests.utils import SleepFrame
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup
from tests.openai_realtime_helpers import (
    SESSION_CREATED,
    SESSION_UPDATED,
    XAI_REALTIME,
    FakeRealtimeServer,
    ServerEventFrame,
    run_realtime,
)

CONVERSATION_CREATED = {
    "type": "conversation.created",
    "conversation": {"id": "conv-1", "object": "realtime.conversation"},
}

APPEND = "input_audio_buffer.append"
CLEAR = "input_audio_buffer.clear"
CANCEL = "response.cancel"
TRUNCATE = "conversation.item.truncate"


class _EventRecorder:
    def __init__(self):
        self.events: list[Any] = []

    async def __call__(self, event: Any):
        self.events.append(event)

    def kinds(self) -> list[str]:
        return [type(e).__name__ for e in self.events]


def _make_service(*, server_vad: bool, **session_kwargs) -> GrokRealtimeLLMService:
    turn_detection = TurnDetection(type="server_vad") if server_vad else None
    return GrokRealtimeLLMService(
        api_key="test-key",
        settings=GrokRealtimeLLMService.Settings(
            session_properties=SessionProperties(turn_detection=turn_detection, **session_kwargs),
        ),
    )


def _make_recorded_service(
    *, server_vad: bool, **session_kwargs
) -> tuple[GrokRealtimeLLMService, _EventRecorder]:
    service = _make_service(server_vad=server_vad, **session_kwargs)
    service.create_task = lambda coroutine, name: asyncio.create_task(coroutine, name=name)
    recorder = _EventRecorder()
    service.send_client_event = recorder  # type: ignore[method-assign]
    return service, recorder


def _server(*, ready: bool = True) -> FakeRealtimeServer:
    """A server that, when ready, sets the session up as soon as the service connects."""
    if not ready:
        return FakeRealtimeServer(XAI_REALTIME)
    return FakeRealtimeServer(
        XAI_REALTIME,
        greeting=[SESSION_CREATED, CONVERSATION_CREATED],
        answers={"session.update": [SESSION_UPDATED]},
    )


async def _run(
    service: GrokRealtimeLLMService, server: FakeRealtimeServer, *frames: Frame
) -> tuple[list[Frame], list[Frame]]:
    # Give the session time to be set up before the frames.
    return await run_realtime(
        service, server, [SleepFrame(sleep=0.05), *frames, SleepFrame(sleep=0.05)]
    )


async def _while_connected(
    service: GrokRealtimeLLMService, action: Callable[[], Awaitable[Any]]
) -> FakeRealtimeServer:
    """Set the service up against a fake server, run an action, and clean it up."""
    server = FakeRealtimeServer(XAI_REALTIME)
    with server.serving():
        await service.setup(
            frame_processor_setup(
                TaskManager(), audio_in_sample_rate=24000, audio_out_sample_rate=24000
            )
        )
        await action()
        await service.cleanup()
    return server


def _audio_frame(data: bytes = b"\xaa\xbb") -> InputAudioRawFrame:
    return InputAudioRawFrame(audio=data, sample_rate=24000, num_channels=1)


def test_default_model_is_grok_voice_latest():
    service = GrokRealtimeLLMService(api_key="test-key")
    assert service.settings.model == "grok-voice-latest"


@pytest.mark.asyncio
@pytest.mark.parametrize("server_vad", [False, True])
async def test_session_update_serializes_explicit_manual_mode(server_vad):
    from unittest.mock import AsyncMock

    props = SessionProperties(
        turn_detection=TurnDetection(type="server_vad") if server_vad else None
    )
    service = GrokRealtimeLLMService(api_key="test-key")
    service._ws_send = AsyncMock()
    await service.send_client_event(events.SessionUpdateEvent(session=props))
    actual = service._ws_send.await_args.args[0]["session"]["turn_detection"]
    assert actual == ({"type": "server_vad"} if server_vad else None)


@pytest.mark.asyncio
async def test_user_audio_dropped_until_session_ready():
    service = _make_service(server_vad=True)
    server = _server(ready=False)

    with patch("pipecat.services.xai.realtime.llm.logger.debug") as mock_debug:
        await _run(service, server, _audio_frame(), _audio_frame())

    assert server.sent_types(APPEND) == []
    drop_calls = [c for c in mock_debug.call_args_list if "Dropping user audio" in str(c)]
    assert len(drop_calls) == 1


@pytest.mark.asyncio
async def test_user_audio_flows_after_session_ready_without_conversation_setup():
    """Audio-only pipelines never create a response; audio must still flow."""
    service = _make_service(server_vad=True)
    server = _server()

    await _run(service, server, _audio_frame(b"\x11\x22"))

    # No conversation was set up, so the session update is all that precedes the audio.
    assert server.sent_types() == ["session.update", APPEND]
    assert server.events(APPEND)[0]["audio"] == base64.b64encode(b"\x11\x22").decode()


@pytest.mark.asyncio
async def test_server_vad_interruption_cancels_without_clearing_input():
    service = _make_service(server_vad=True)
    server = _server()

    await _run(service, server, _audio_frame(), InterruptionFrame())

    assert server.sent_types(APPEND, CLEAR, CANCEL) == [APPEND, CANCEL]


@pytest.mark.asyncio
async def test_manual_turn_interruption_preserves_the_interrupting_user_audio():
    service = _make_service(server_vad=False)
    server = _server()

    await _run(service, server, _audio_frame(), InterruptionFrame())

    assert server.sent_types(APPEND, CLEAR, CANCEL) == [APPEND, CANCEL]


@pytest.mark.asyncio
async def test_tool_reply_waits_for_manual_user_turn_commit():
    from unittest.mock import AsyncMock

    from pipecat.processors.aggregators.llm_context import LLMContext

    service, recorder = _make_recorded_service(server_vad=False)
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext()
    service.push_frame = AsyncMock()
    await service._handle_user_started_speaking(None)
    service._results_awaiting_response = True
    await service._create_response()
    assert recorder.kinds() == []
    assert service._response_create_owed
    await service._handle_user_stopped_speaking(None)
    # The API can start a response before it processes the commit; the reply
    # would then omit the user's turn. Wait for the acknowledgement.
    assert recorder.kinds() == ["InputAudioBufferCommitEvent"]
    await service._handle_evt_audio_committed(None)
    assert recorder.kinds() == ["InputAudioBufferCommitEvent", "ResponseCreateEvent"]


@pytest.mark.asyncio
@pytest.mark.parametrize("acknowledged", [True, False])
async def test_manual_audio_without_context_creates_one_response(monkeypatch, acknowledged):
    from unittest.mock import AsyncMock

    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.services.xai.realtime import llm

    monkeypatch.setattr(llm, "AUDIO_COMMIT_ACK_TIMEOUT_SECONDS", 0.01)
    service, recorder = _make_recorded_service(server_vad=False)
    service._api_session_ready = True
    service.push_frame = AsyncMock()
    assert service._context is None
    await service._handle_user_stopped_speaking(None)
    recovery = service._audio_commit_fallback
    if acknowledged:
        await service._handle_evt_audio_committed(None)
    else:
        await asyncio.wait_for(recovery, 1)
    await service._handle_evt_audio_committed(None)
    assert recorder.kinds() == ["InputAudioBufferCommitEvent", "ResponseCreateEvent"]
    assert service._llm_needs_conversation_setup

    service._response_active = False
    service._context = LLMContext([{"role": "user", "content": "Initial context"}])
    await service._create_response()
    assert recorder.kinds()[2:] == [
        "ConversationItemCreateEvent",
        "SessionUpdateEvent",
        "ResponseCreateEvent",
    ]
    assert not service._llm_needs_conversation_setup


@pytest.mark.asyncio
async def test_context_free_manual_response_waits_for_resumed_speech():
    from unittest.mock import AsyncMock

    service, recorder = _make_recorded_service(server_vad=False)
    service._api_session_ready = True
    service.push_frame = AsyncMock()
    await service._handle_user_stopped_speaking(None)
    await service._handle_user_started_speaking(None)
    await service._handle_evt_audio_committed(None)
    assert recorder.kinds() == ["InputAudioBufferCommitEvent"]
    await service._handle_user_stopped_speaking(None)
    assert recorder.kinds() == ["InputAudioBufferCommitEvent", "InputAudioBufferCommitEvent"]
    await service._handle_evt_audio_committed(None)
    assert recorder.kinds() == [
        "InputAudioBufferCommitEvent",
        "InputAudioBufferCommitEvent",
        "ResponseCreateEvent",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("resumes_speaking", [False, True])
async def test_tool_reply_cannot_overtake_an_in_progress_audio_commit(resumes_speaking):
    from unittest.mock import AsyncMock

    from pipecat.processors.aggregators.llm_context import LLMContext

    service, recorder = _make_recorded_service(server_vad=False)
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext()
    service.push_frame = AsyncMock()
    committing, release = asyncio.Event(), asyncio.Event()

    async def send(event):
        if isinstance(event, events.InputAudioBufferCommitEvent):
            committing.set()
            await release.wait()
        await recorder(event)

    service.send_client_event = send
    await service._handle_user_started_speaking(None)
    stopped = asyncio.create_task(service._handle_user_stopped_speaking(None))
    try:
        await asyncio.wait_for(committing.wait(), 1)
        service._results_awaiting_response = True
        await service._create_response()
        before_commit = recorder.kinds()
        if resumes_speaking:
            await service._handle_user_started_speaking(None)
    finally:
        release.set()
        await stopped

    assert before_commit == []
    assert recorder.kinds() == ["InputAudioBufferCommitEvent"]
    await service._handle_evt_audio_committed(None)
    assert recorder.kinds() == ["InputAudioBufferCommitEvent"] + (
        [] if resumes_speaking else ["ResponseCreateEvent"]
    )
    if resumes_speaking:
        assert service._user_speaking
        await service._handle_user_stopped_speaking(None)
        await service._handle_evt_audio_committed(None)
        assert recorder.kinds() == [
            "InputAudioBufferCommitEvent",
            "InputAudioBufferCommitEvent",
            "ResponseCreateEvent",
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("acknowledged_first", [True, False])
async def test_manual_response_waits_for_previous_response_to_finish(acknowledged_first):
    from unittest.mock import AsyncMock

    from pipecat.processors.aggregators.llm_context import LLMContext

    service, recorder = _make_recorded_service(server_vad=False)
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext()
    service.push_frame = AsyncMock()
    service._response_active = True
    await service._handle_user_stopped_speaking(None)
    assert recorder.kinds() == ["InputAudioBufferCommitEvent"]
    done = events.ResponseDone(
        type="response.done",
        event_id="event-done",
        response=events.Response(
            id="response-a", object="realtime.response", status="completed", output=[]
        ),
    )
    # Either order of acknowledgement and response completion yields one reply.
    if acknowledged_first:
        await service._handle_evt_audio_committed(None)
        assert recorder.kinds() == ["InputAudioBufferCommitEvent"]
        await service._handle_evt_response_done(done)
    else:
        await service._handle_evt_response_done(done)
        assert recorder.kinds() == ["InputAudioBufferCommitEvent"]
        await service._handle_evt_audio_committed(None)
    assert recorder.kinds() == ["InputAudioBufferCommitEvent", "ResponseCreateEvent"]


@pytest.mark.asyncio
async def test_unacknowledged_manual_commit_releases_the_response_after_its_bound(monkeypatch):
    from unittest.mock import AsyncMock

    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.services.xai.realtime import llm

    monkeypatch.setattr(llm, "AUDIO_COMMIT_ACK_TIMEOUT_SECONDS", 0.05)
    service, recorder = _make_recorded_service(server_vad=False)
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext()
    service.push_frame = AsyncMock()
    await service._handle_user_stopped_speaking(None)
    assert recorder.kinds() == ["InputAudioBufferCommitEvent"]
    await asyncio.sleep(0.2)
    assert recorder.kinds() == ["InputAudioBufferCommitEvent", "ResponseCreateEvent"]
    # A late acknowledgement after the fallback starts nothing further.
    await service._handle_evt_audio_committed(None)
    assert recorder.kinds() == ["InputAudioBufferCommitEvent", "ResponseCreateEvent"]


@pytest.mark.asyncio
async def test_ignored_manual_commit_is_replayed_after_clearing_the_buffer(monkeypatch):
    from unittest.mock import AsyncMock

    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.services.xai.realtime import llm

    monkeypatch.setattr(llm, "AUDIO_COMMIT_ACK_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(llm, "REPLAY_APPEND_BYTES", 4)
    service, recorder = _make_recorded_service(server_vad=False)
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext()
    service.push_frame = AsyncMock()

    async def send(event):
        await recorder(event)
        # The API acknowledges clearing, then the replayed commit.
        if isinstance(event, events.InputAudioBufferClearEvent):
            service._input_cleared.set()

    service.send_client_event = send
    turn = b"\x01\x02\x03\x04\x05\x06"
    await service._send_user_audio(_audio_frame(turn))
    await service._handle_user_stopped_speaking(None)
    # Speech after the commit belongs to the next turn and must survive the clear.
    await service._send_user_audio(_audio_frame(b"\x07\x08"))
    await asyncio.sleep(0.08)
    kinds = recorder.kinds()
    assert kinds == [
        "InputAudioBufferAppendEvent",
        "InputAudioBufferCommitEvent",
        "InputAudioBufferAppendEvent",
        "InputAudioBufferClearEvent",
        "InputAudioBufferAppendEvent",
        "InputAudioBufferAppendEvent",
        "InputAudioBufferCommitEvent",
        "InputAudioBufferAppendEvent",
    ]
    replayed = b"".join(base64.b64decode(e.audio) for e in recorder.events[4:6])
    assert replayed == turn
    assert base64.b64decode(recorder.events[7].audio) == b"\x07\x08"
    # No reply is requested until the replayed commit is acknowledged.
    assert "ResponseCreateEvent" not in kinds
    recovery = service._audio_commit_fallback
    await service._handle_evt_audio_committed(None)
    await asyncio.wait_for(recovery, 1)
    assert recorder.kinds()[-1] == "ResponseCreateEvent"
    assert recorder.kinds().count("ResponseCreateEvent") == 1
    await asyncio.sleep(0.1)
    assert recorder.kinds().count("ResponseCreateEvent") == 1
    assert service._turn_audio == bytearray(b"\x07\x08")


@pytest.mark.asyncio
async def test_unsolicited_commit_acknowledgement_starts_no_response():
    from unittest.mock import AsyncMock

    from pipecat.processors.aggregators.llm_context import LLMContext

    service, recorder = _make_recorded_service(server_vad=False)
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext()
    service.push_frame = AsyncMock()
    await service._handle_evt_audio_committed(None)
    assert recorder.kinds() == []
    assert not service._audio_commit_in_progress


@pytest.mark.asyncio
async def test_client_controlled_commit_does_not_send_duplicate_response_create():
    from unittest.mock import AsyncMock

    from pipecat.processors.aggregators.llm_context import LLMContext

    service, recorder = _make_recorded_service(server_vad=False)
    service._llm_needs_conversation_setup = False
    service._context = LLMContext()
    service.push_frame = AsyncMock()
    await service._handle_evt_session_updated(
        events.SessionUpdatedEvent(
            type="session.updated",
            event_id="evt-cc",
            session=events.SessionProperties(
                turn_detection=events.TurnDetection(type="client_controlled"),
            ),
        )
    )
    assert service._api_session_ready
    assert service._server_turn_detection_type == "client_controlled"
    await service._commit_audio_turn()
    await service._handle_evt_audio_committed(None)
    assert recorder.kinds() == ["InputAudioBufferCommitEvent"]
    assert not service._audio_commit_in_progress


@pytest.mark.asyncio
async def test_late_cancelled_audio_and_transcript_cannot_restart_playback():
    service = _make_service(
        server_vad=True,
        audio=AudioConfiguration(output=AudioOutput(format=PCMAudioFormat(rate=24000))),
    )
    server = _server()

    def audio(response_id: str) -> dict[str, Any]:
        return {
            "type": "response.output_audio.delta",
            "response_id": response_id,
            "item_id": f"audio-{response_id}",
            "output_index": 0,
            "content_index": 0,
            "delta": base64.b64encode(bytes(960)).decode(),
        }

    stale_transcript = {
        "type": "response.output_audio_transcript.delta",
        "response_id": "response-a",
        "item_id": "audio-response-a",
        "output_index": 0,
        "content_index": 0,
        "delta": "Stale response.",
    }

    down, _ = await _run(
        service,
        server,
        ServerEventFrame(audio("response-a")),
        SleepFrame(sleep=0.05),
        InterruptionFrame(),
        SleepFrame(sleep=0.05),
        ServerEventFrame(audio("response-a")),
        ServerEventFrame(stale_transcript),
        SleepFrame(sleep=0.05),
        ServerEventFrame(audio("response-b")),
    )

    assert len([f for f in down if isinstance(f, TTSAudioRawFrame)]) == 2
    assert not [f for f in down if isinstance(f, TextFrame) and "Stale response." in f.text]


@pytest.mark.asyncio
async def test_interruption_truncates_in_flight_audio_on_the_wire():
    service = _make_service(
        server_vad=True,
        audio=AudioConfiguration(output=AudioOutput(format=PCMAudioFormat(rate=24000))),
    )
    server = _server()
    audio_delta = {
        "type": "response.output_audio.delta",
        "response_id": "resp-1",
        "item_id": "item-audio",
        "output_index": 0,
        "content_index": 0,
        # 1s at 24kHz mono 16-bit.
        "delta": base64.b64encode(bytes(48000)).decode(),
    }

    await _run(
        service,
        server,
        ServerEventFrame(audio_delta),
        SleepFrame(sleep=0.1),
        InterruptionFrame(),
        # The truncated response is no longer tracked, so this one truncates nothing.
        InterruptionFrame(),
    )

    assert server.sent_types(CANCEL, TRUNCATE) == [CANCEL, TRUNCATE, CANCEL]
    [truncate] = server.events(TRUNCATE)
    assert truncate["item_id"] == "item-audio"
    assert truncate["content_index"] == 0
    assert 0 < truncate["audio_end_ms"] <= 1000


@pytest.mark.asyncio
async def test_delete_conversation_item_sends_client_event():
    service = _make_service(server_vad=True)
    server = await _while_connected(service, lambda: service.delete_conversation_item("item-1"))
    assert server.sent_types() == ["conversation.item.delete"]
    assert server.sent[0]["item_id"] == "item-1"


@pytest.mark.asyncio
async def test_force_message_sends_force_message_item():
    service = _make_service(server_vad=True)
    server = await _while_connected(
        service, lambda: service.force_message("This call is being recorded.")
    )
    assert server.sent_types() == ["conversation.item.create"]
    item = server.sent[0]["item"]
    assert item["type"] == "force_message"
    assert item["content"][0]["text"] == "This call is being recorded."


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["recommit", "restore"])
async def test_late_acknowledgements_cannot_cancel_replay_or_mix_resumed_speech(monkeypatch, phase):
    from unittest.mock import AsyncMock

    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.services.xai.realtime import llm

    monkeypatch.setattr(llm, "AUDIO_COMMIT_ACK_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(llm, "REPLAY_APPEND_BYTES", 4)
    service, recorder = _make_recorded_service(server_vad=False)
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext()
    service.push_frame = AsyncMock()
    turn, following, resumed = b"abcdefgh", b"ij", b"kl"
    reached, release = asyncio.Event(), asyncio.Event()
    replaying = False
    recommitting = False

    async def send(event):
        nonlocal replaying, recommitting
        await recorder(event)
        current = None
        if isinstance(event, events.InputAudioBufferClearEvent):
            replaying = True
            service._input_cleared.set()
            current = "clear"
        elif replaying and isinstance(event, events.InputAudioBufferCommitEvent):
            recommitting = True
            current = "recommit"
        elif replaying and isinstance(event, events.InputAudioBufferAppendEvent):
            current = "restore" if recommitting else "append"
        if current == phase and not reached.is_set():
            reached.set()
            await release.wait()

    service.send_client_event = send
    await service._send_user_audio(_audio_frame(turn))
    await service._handle_user_stopped_speaking(None)
    await service._send_user_audio(_audio_frame(following))
    recovery = service._audio_commit_fallback
    await asyncio.wait_for(reached.wait(), 1)
    await service._handle_evt_audio_committed(None)
    await service._handle_evt_audio_committed(None)
    await service._send_user_audio(_audio_frame(resumed))
    assert not recovery.cancelled() and not recovery.done()
    assert "ResponseCreateEvent" not in recorder.kinds()
    release.set()
    await asyncio.wait_for(recovery, 1)
    kinds = recorder.kinds()
    clear = kinds.index("InputAudioBufferClearEvent")
    commit = kinds.index("InputAudioBufferCommitEvent", clear)
    assert b"".join(base64.b64decode(e.audio) for e in recorder.events[clear + 1 : commit]) == turn
    after = [
        e
        for e in recorder.events[commit + 1 :]
        if isinstance(e, events.InputAudioBufferAppendEvent)
    ]
    assert b"".join(base64.b64decode(e.audio) for e in after) == following + resumed
    assert service._turn_audio == following + resumed
    assert kinds.count("InputAudioBufferCommitEvent") == 2
    assert kinds.count("ResponseCreateEvent") == 1
    await service._handle_evt_audio_committed(None)
    assert recorder.kinds().count("ResponseCreateEvent") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["clear", "append"])
async def test_original_acknowledged_before_recommit_stops_the_replay(monkeypatch, phase):
    """A slow original acknowledgement must not commit the same turn twice."""
    from unittest.mock import AsyncMock

    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.services.xai.realtime import llm

    monkeypatch.setattr(llm, "AUDIO_COMMIT_ACK_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(llm, "REPLAY_APPEND_BYTES", 4)
    service, recorder = _make_recorded_service(server_vad=False)
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext()
    service.push_frame = AsyncMock()
    turn, following, resumed = b"abcdefgh", b"ij", b"kl"
    reached, release = asyncio.Event(), asyncio.Event()
    replaying = False

    async def send(event):
        nonlocal replaying
        await recorder(event)
        current = None
        if isinstance(event, events.InputAudioBufferClearEvent):
            service._input_cleared.set()
            current = "clear" if not replaying else None
            replaying = True
        elif replaying and isinstance(event, events.InputAudioBufferAppendEvent):
            current = "append"
        if current == phase and not reached.is_set():
            reached.set()
            await release.wait()

    service.send_client_event = send
    await service._send_user_audio(_audio_frame(turn))
    await service._handle_user_stopped_speaking(None)
    await service._send_user_audio(_audio_frame(following))
    recovery = service._audio_commit_fallback
    await asyncio.wait_for(reached.wait(), 1)
    await service._handle_evt_audio_committed(None)
    await service._send_user_audio(_audio_frame(resumed))
    release.set()
    await asyncio.wait_for(recovery, 1)
    kinds = recorder.kinds()
    assert kinds.count("InputAudioBufferCommitEvent") == 1
    last_clear = len(kinds) - 1 - kinds[::-1].index("InputAudioBufferClearEvent")
    if phase == "append":
        # The partial replay is cleared rather than left for the next turn.
        assert kinds.count("InputAudioBufferClearEvent") == 2
    else:
        # Acknowledged before any replay bytes were sent: nothing to clear again.
        assert kinds.count("InputAudioBufferClearEvent") == 1
    restored = [
        e
        for e in recorder.events[last_clear + 1 :]
        if isinstance(e, events.InputAudioBufferAppendEvent)
    ]
    assert b"".join(base64.b64decode(e.audio) for e in restored) == following + resumed
    assert service._turn_audio == following + resumed
    assert kinds.count("ResponseCreateEvent") == 1
    assert not service._audio_commit_in_progress


@pytest.mark.asyncio
async def test_commit_behind_a_cancelled_response_is_not_replayed_while_it_finishes(monkeypatch):
    """The API acknowledges a commit only after a cancelled response is done."""
    from unittest.mock import AsyncMock

    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.services.xai.realtime import llm

    monkeypatch.setattr(llm, "AUDIO_COMMIT_ACK_TIMEOUT_SECONDS", 0.05)
    service, recorder = _make_recorded_service(server_vad=False)
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext()
    service.push_frame = AsyncMock()
    service._response_active = True
    service._current_response_id = "speaking"
    await service._handle_interruption()
    await service._send_user_audio(_audio_frame(b"ab"))
    await service._handle_user_stopped_speaking(None)
    recovery = service._audio_commit_fallback
    # Well past the acknowledgement bound, the cancelled response still runs.
    await asyncio.sleep(0.2)
    assert "InputAudioBufferClearEvent" not in recorder.kinds()
    cancelled = SimpleNamespace(
        usage=None, response=SimpleNamespace(usage=None, status="cancelled", output=[])
    )
    await service._handle_evt_response_done(cancelled)
    await service._handle_evt_audio_committed(None)
    await asyncio.sleep(0.1)
    assert recovery.cancelled() or recovery.done()
    kinds = recorder.kinds()
    assert "InputAudioBufferClearEvent" not in kinds
    assert kinds.count("InputAudioBufferCommitEvent") == 1


@pytest.mark.asyncio
async def test_a_cancel_that_never_finishes_still_allows_recovery(monkeypatch):
    from unittest.mock import AsyncMock

    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.services.xai.realtime import llm

    monkeypatch.setattr(llm, "AUDIO_COMMIT_ACK_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(llm, "CANCEL_SETTLE_TIMEOUT_SECONDS", 0.05)
    service, recorder = _make_recorded_service(server_vad=False)
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext()
    service.push_frame = AsyncMock()

    async def send(event):
        await recorder(event)
        if isinstance(event, events.InputAudioBufferClearEvent):
            service._input_cleared.set()

    service.send_client_event = send
    service._response_active = True
    await service._handle_interruption()
    await service._send_user_audio(_audio_frame(b"ab"))
    await service._handle_user_stopped_speaking(None)
    await asyncio.sleep(0.2)
    kinds = recorder.kinds()
    assert "InputAudioBufferClearEvent" in kinds
    assert kinds.count("InputAudioBufferCommitEvent") == 2


@pytest.mark.asyncio
async def test_next_completed_turn_waits_for_recovery_and_is_committed_separately(monkeypatch):
    from unittest.mock import AsyncMock

    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.services.xai.realtime import llm

    monkeypatch.setattr(llm, "AUDIO_COMMIT_ACK_TIMEOUT_SECONDS", 0.01)
    service, recorder = _make_recorded_service(server_vad=False)
    service._api_session_ready = True
    service._llm_needs_conversation_setup = False
    service._context = LLMContext()
    service.push_frame = AsyncMock()
    reached, release = asyncio.Event(), asyncio.Event()

    async def send(event):
        await recorder(event)
        if isinstance(event, events.InputAudioBufferClearEvent):
            reached.set()
            await release.wait()
            service._input_cleared.set()

    service.send_client_event = send
    await service._send_user_audio(_audio_frame(b"ab"))
    await service._handle_user_stopped_speaking(None)
    recovery = service._audio_commit_fallback
    await asyncio.wait_for(reached.wait(), 1)
    await service._handle_user_started_speaking(None)
    await service._send_user_audio(_audio_frame(b"cd"))
    await service._handle_user_stopped_speaking(None)
    assert service._pending_commit_audio == b"ab"
    release.set()
    await asyncio.wait_for(recovery, 1)
    assert service._pending_commit_audio == b"cd"
    assert recorder.kinds().count("InputAudioBufferCommitEvent") == 3
    await service._handle_evt_audio_committed(None)
    assert recorder.kinds().count("ResponseCreateEvent") == 1


@pytest.mark.asyncio
async def test_disconnect_joins_replay_before_clearing_audio_state(monkeypatch):
    from unittest.mock import AsyncMock

    from pipecat.services.xai.realtime import llm

    monkeypatch.setattr(llm, "AUDIO_COMMIT_ACK_TIMEOUT_SECONDS", 0.01)
    service, recorder = _make_recorded_service(server_vad=False)
    service._api_session_ready = True
    reached = asyncio.Event()

    async def send(event):
        await recorder(event)
        if isinstance(event, events.InputAudioBufferClearEvent):
            reached.set()
            await asyncio.Event().wait()

    service.send_client_event = send
    service.push_frame = AsyncMock()
    await service._send_user_audio(_audio_frame(b"ab"))
    await service._handle_user_stopped_speaking(None)
    recovery = service._audio_commit_fallback
    await asyncio.wait_for(reached.wait(), 1)
    await service._send_user_audio(_audio_frame(b"cd"))
    await service._disconnect()
    assert recovery.done() and recovery.cancelled()
    assert not service._audio_commit_in_progress and not service._audio_recovering
    assert not service._turn_audio and not service._recovery_audio
    assert recorder.kinds().count("InputAudioBufferCommitEvent") == 1
