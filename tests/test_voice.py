import io
import struct
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from inkling_server import app as app_module
from inkling_server.settings import VoiceSettings
from inkling_server.tts_worker import split_speech_chunks
from inkling_server.voice import (
    VoiceManager,
    int_to_spoken_words,
    normalize_audio_to_wav,
    prepare_text_for_speech,
    spell_out_numbers_for_speech,
)
from inkling_server.wake import (
    FRAME_BYTES,
    SileroVadStream,
    WakeEngineSession,
    match_wake_word,
    vad_available,
)


def _make_silence_wav(num_samples: int = 1600, sample_rate: int = 16000) -> bytes:
    data = b"\x00\x00" * num_samples
    buf = io.BytesIO()
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + len(data)))
    buf.write(b"WAVEfmt ")
    buf.write(struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16))
    buf.write(b"data")
    buf.write(struct.pack("<I", len(data)))
    buf.write(data)
    return buf.getvalue()


class VoiceUnitTests(unittest.TestCase):
    def test_prepare_text_for_speech_strips_markdown_and_code_blocks(self):
        raw = (
            "# Hello **World**\n"
            "Here is a [link](https://example.com) and `inline_code`.\n"
            "```applet\n<div>hidden code</div>\n```\n"
            "| A | B |\n| --- | --- |\n| 1 | 2 |\n"
            "- First item\n"
        )
        cleaned = prepare_text_for_speech(raw)
        self.assertIn("Hello World", cleaned)
        self.assertIn("link", cleaned)
        self.assertIn("inline_code", cleaned)
        self.assertNotIn("hidden code", cleaned)
        self.assertNotIn("```", cleaned)
        self.assertNotIn("https://example.com", cleaned)

    def test_spell_out_numbers_for_speech_currencies_and_units(self):
        self.assertEqual(
            spell_out_numbers_for_speech("That costs $214,205 today."),
            "That costs two hundred and fourteen thousand two hundred and five dollars today.",
        )
        self.assertEqual(
            spell_out_numbers_for_speech("About $214,000 total."),
            "About two hundred and fourteen thousand dollars total.",
        )
        self.assertEqual(spell_out_numbers_for_speech("$1 and $19.99 and $0.75"), "one dollar and nineteen dollars and ninety-nine cents and seventy-five cents")
        self.assertEqual(spell_out_numbers_for_speech("$2.5M revenue"), "two point five million dollars revenue")
        self.assertEqual(spell_out_numbers_for_speech("Up 25% or -3.5%."), "Up twenty-five percent or minus three point five percent.")
        self.assertEqual(spell_out_numbers_for_speech("Pi is 3.14 and count is 1,000,000."), "Pi is three point one four and count is one million.")
        self.assertEqual(spell_out_numbers_for_speech("1st, 2nd, 3rd, and 21st place."), "first, second, third, and twenty-first place.")
        self.assertEqual(spell_out_numbers_for_speech("Meet at 3:30 PM or 9:00."), "Meet at three thirty PM or nine o'clock.")
        self.assertEqual(spell_out_numbers_for_speech("Pick 3-5 items."), "Pick three to five items.")
        self.assertEqual(int_to_spoken_words(1005), "one thousand and five")
        # Technical identifiers and dotted versions/IPs must not be mangled
        self.assertEqual(
            spell_out_numbers_for_speech("Using Qwen3 v2 mp3 on 127.0.0.1 and UTF-8"),
            "Using Qwen3 v2 mp3 on 127.0.0.1 and UTF-8",
        )
        # End-to-end through prepare_text_for_speech
        spoken = prepare_text_for_speech("Total is **$214,205** (up 12.5%).")
        self.assertEqual(
            spoken,
            "Total is two hundred and fourteen thousand two hundred and five dollars (up twelve point five percent).",
        )

    def test_split_speech_chunks_respects_sentence_boundaries(self):
        text = "First sentence here. Second sentence here! Third sentence is also quite nice."
        chunks = split_speech_chunks(text, max_chars=45)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(all(len(c) <= 45 for c in chunks))
        self.assertEqual(" ".join(chunks), text)

    def test_normalize_audio_to_wav_validates_and_passes_wav(self):
        wav = _make_silence_wav()
        self.assertEqual(normalize_audio_to_wav(wav), wav)
        with self.assertRaises(ValueError):
            normalize_audio_to_wav(b"tiny")

    def test_voice_settings_validation(self):
        cfg = VoiceSettings()
        self.assertEqual(cfg.tts_engine, "magpie")
        self.assertEqual(cfg.magpie_voice, "Aria")
        self.assertAlmostEqual(cfg.magpie_speed, 1.40)
        self.assertTrue(cfg.thinking_fillers)
        self.assertEqual(cfg.kokoro_voice, "af_heart")
        self.assertEqual(cfg.tts_speaker, "Ryan")
        self.assertEqual(cfg.stt_right_context, 1)
        with self.assertRaises(ValueError):
            VoiceSettings(tts_speaker="NotARealSpeaker")
        with self.assertRaises(ValueError):
            VoiceSettings(magpie_voice="NotAMagpieVoice")
        with self.assertRaises(ValueError):
            VoiceSettings(stt_right_context=99)

    def test_voice_api_routes_with_mocked_manager(self):
        wav = _make_silence_wav()
        client = TestClient(app_module.app)

        with (
            patch.object(app_module.voice_manager, "synthesize", new=AsyncMock(return_value=(wav, {"X-Audio-Duration": "0.1", "X-Sample-Rate": "16000"}))),
            patch.object(app_module.voice_manager, "transcribe", new=AsyncMock(return_value={"text": "Hello Inkling", "elapsed_seconds": 0.12})),
        ):
            status_resp = client.get("/api/voice/status")
            self.assertEqual(status_resp.status_code, 200)
            body = status_resp.json()
            self.assertIn("stt", body)
            self.assertIn("tts", body)

            # Status endpoint includes voice capability metadata
            api_status = client.get("/api/status").json()
            self.assertIn("voice", api_status)

            # TTS route returns WAV audio
            tts_resp = client.post("/api/voice/tts", json={"text": "Hello **Inkling**", "speaker": "Ryan"})
            self.assertEqual(tts_resp.status_code, 200)
            self.assertEqual(tts_resp.headers["content-type"], "audio/wav")
            self.assertTrue(tts_resp.content.startswith(b"RIFF"))

            # OpenAI-compatible speech endpoint
            oa_tts = client.post("/v1/audio/speech", json={"model": "qwen3-tts", "input": "Hi", "voice": "Serena"})
            self.assertEqual(oa_tts.status_code, 200)
            self.assertTrue(oa_tts.content.startswith(b"RIFF"))

            # STT multipart upload
            stt_resp = client.post("/api/voice/stt", files={"file": ("clip.wav", wav, "audio/wav")})
            self.assertEqual(stt_resp.status_code, 200)
            self.assertEqual(stt_resp.json()["text"], "Hello Inkling")

            # OpenAI-compatible transcription endpoint
            oa_stt = client.post("/v1/audio/transcriptions", files={"file": ("clip.wav", wav, "audio/wav")})
            self.assertEqual(oa_stt.status_code, 200)
            self.assertEqual(oa_stt.json()["text"], "Hello Inkling")

            # Foreign origin blocked on /api/voice/tts
            csrf_resp = client.post("/api/voice/tts", json={"text": "Hi"}, headers={"origin": "https://evil.example"})
            self.assertEqual(csrf_resp.status_code, 403)

    def test_voice_manager_reports_missing_paths_cleanly(self):
        mgr = VoiceManager(
            lambda: VoiceSettings(tts_model_path="Z:/nonexistent/tts", stt_model_path="Z:/nonexistent/asr.gguf"),
            nemo_exe=app_module.Path("Z:/nonexistent/nemo.exe"),
            nemo_models_dir=app_module.Path("Z:/nonexistent/nemo_models"),
            tts_site=app_module.Path("Z:/nonexistent/site"),
            kokoro_dir=app_module.Path("Z:/nonexistent/kokoro"),
        )
        st = mgr.status()
        self.assertFalse(st["stt"]["available"])
        self.assertFalse(st["tts"]["available"])
        self.assertFalse(st["wake"]["available"])
        self.assertEqual(set(st["tts"]["engines"].keys()), {"magpie", "kokoro", "qwen3"})

    def test_match_wake_word_computer_single_breath_and_bare(self):
        self.assertEqual(match_wake_word("Computer, set a 5 minute timer.", "computer"), (True, "set a 5 minute timer."))
        self.assertEqual(match_wake_word("Hey computer.", "computer"), (True, ""))
        self.assertEqual(match_wake_word("computer", "computer"), (True, ""))
        self.assertEqual(match_wake_word("OK computer what time is it", "computer"), (True, "what time is it"))
        self.assertEqual(match_wake_word("Just chatting about my day.", "computer"), (False, ""))
        self.assertEqual(match_wake_word("One two three four five computer", "computer"), (False, ""))

    def test_silero_vad_onnx_runs_on_cpu(self):
        self.assertTrue(vad_available())
        vad = SileroVadStream()
        silence = b"\x00" * (FRAME_BYTES * 4)
        frames = vad.feed(silence)
        self.assertEqual(len(frames), 4)
        self.assertTrue(all(0.0 <= prob <= 0.5 for _, prob in frames))

    def test_wake_engine_session_single_breath_and_followup(self):
        import asyncio

        class FakeVad:
            def __init__(self, probs):
                self._probs = list(probs)
                self._idx = 0

            def reset(self):
                pass

            def feed(self, pcm_bytes):
                out = []
                n = len(pcm_bytes) // FRAME_BYTES
                for _ in range(n):
                    p = self._probs[self._idx] if self._idx < len(self._probs) else 0.0
                    self._idx += 1
                    out.append((b"\x01\x00" * (FRAME_BYTES // 2), p))
                return out

        # Single-breath command: 10 speech frames + 25 silence frames
        probs = [0.9] * 10 + [0.05] * 25
        mock_transcribe = AsyncMock(return_value={"text": "Computer, turn on the timer."})
        session = WakeEngineSession(mock_transcribe, wake_word="computer", vad_stream=FakeVad(probs))
        events = asyncio.run(session.process_pcm16(b"\x00" * (FRAME_BYTES * len(probs))))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "wake.command")
        self.assertEqual(events[0]["command"], "turn on the timer.")
        self.assertEqual(session.mode, "armed")

        # Bare wake ("Computer") -> enters followup -> user speaks command -> wake.command
        probs2 = [0.9] * 8 + [0.05] * 25 + [0.9] * 10 + [0.05] * 40
        mock_transcribe2 = AsyncMock(side_effect=[{"text": "Computer."}, {"text": "What is two plus two?"}])
        session2 = WakeEngineSession(mock_transcribe2, wake_word="computer", vad_stream=FakeVad(probs2))
        events2 = asyncio.run(session2.process_pcm16(b"\x00" * (FRAME_BYTES * len(probs2))))
        types = [e["type"] for e in events2]
        self.assertEqual(types, ["wake.detected", "wake.hearing_command", "wake.command"])
        self.assertEqual(events2[-1]["command"], "What is two plus two?")
        self.assertEqual(session2.mode, "armed")

    def test_wake_websocket_handshake_and_config(self):
        client = TestClient(app_module.app)
        with client.websocket_connect("/api/voice/wake") as ws:
            ready = ws.receive_json()
            self.assertEqual(ready["type"], "wake.ready")
            self.assertEqual(ready["wake_word"], "computer")
            ws.send_json({"type": "wake.config", "wake_word": "computer", "vad_threshold": 0.4})
            cfg = ws.receive_json()
            self.assertEqual(cfg["type"], "wake.configured")
            self.assertAlmostEqual(cfg["vad_threshold"], 0.4)

    def test_voice_catalog_resolution_and_api_tools(self):
        cfg_box = [VoiceSettings()]
        mgr = VoiceManager(lambda: cfg_box[0])

        catalog = mgr.list_voices()
        self.assertEqual(catalog["active_engine"], "magpie")
        self.assertEqual(catalog["active_voice"], "Aria")
        self.assertEqual(set(catalog["engines"].keys()), {"magpie", "kokoro", "qwen3"})
        self.assertIn("Leo", catalog["engines"]["magpie"]["voices"])

        # Case-insensitive resolution on active engine
        res_leo = mgr.resolve_voice_change(voice="leo", speed=1.3)
        self.assertEqual(res_leo["active_engine"], "magpie")
        self.assertEqual(res_leo["active_voice"], "Leo")
        self.assertEqual(res_leo["voice_settings"].magpie_voice, "Leo")
        self.assertAlmostEqual(res_leo["voice_settings"].magpie_speed, 1.3)

        # Auto-engine detection by voice name (Kokoro suffix + Qwen3 speaker)
        res_bella = mgr.resolve_voice_change(voice="bella")
        self.assertEqual(res_bella["active_engine"], "kokoro")
        self.assertEqual(res_bella["active_voice"], "af_bella")
        self.assertEqual(res_bella["voice_settings"].kokoro_voice, "af_bella")

        res_serena = mgr.resolve_voice_change(voice="serena")
        self.assertEqual(res_serena["active_engine"], "qwen3")
        self.assertEqual(res_serena["active_voice"], "Serena")
        self.assertEqual(res_serena["voice_settings"].tts_speaker, "Serena")

        with self.assertRaises(ValueError):
            mgr.resolve_voice_change(engine="magpie", voice="TotallyUnknownVoice")

        # API routes: GET /api/voice/voices, GET /api/voice/tools, PUT /api/voice/config, POST /api/voice/call
        class FakeService:
            def __init__(self):
                from inkling_server.settings import Settings
                self.settings = Settings()

            async def update_settings(self, new_settings):
                self.settings = new_settings
                return {"settings": self.settings.model_dump()}

        fake_svc = FakeService()
        local_mgr = VoiceManager(lambda: fake_svc.settings.voice)
        with (
            patch("inkling_server.app.service", fake_svc),
            patch("inkling_server.app.voice_manager", local_mgr),
        ):
            client = TestClient(app_module.app)

            voices_resp = client.get("/api/voice/voices")
            self.assertEqual(voices_resp.status_code, 200)
            self.assertEqual(voices_resp.json()["active_voice"], "Aria")

            tools_resp = client.get("/api/voice/tools")
            self.assertEqual(tools_resp.status_code, 200)
            tool_names = [t["function"]["name"] for t in tools_resp.json()["tools"]]
            self.assertEqual(tool_names, ["voice_list", "voice_set"])

            # Foreign origin blocked on PUT /api/voice/config and POST /api/voice/call
            self.assertEqual(
                client.put("/api/voice/config", json={"voice": "Leo"}, headers={"origin": "https://evil.example"}).status_code,
                403,
            )
            self.assertEqual(
                client.post("/api/voice/call", json={"name": "voice_list", "arguments": {}}, headers={"origin": "https://evil.example"}).status_code,
                403,
            )

            # Switch voice via PUT /api/voice/config
            put_resp = client.put("/api/voice/config", json={"engine": "magpie", "voice": "Sofia", "speed": 1.45})
            self.assertEqual(put_resp.status_code, 200)
            put_data = put_resp.json()
            self.assertEqual(put_data["active_engine"], "magpie")
            self.assertEqual(put_data["active_voice"], "Sofia")
            self.assertAlmostEqual(fake_svc.settings.voice.magpie_speed, 1.45)

            # List and switch voice via POST /api/voice/call
            call_list = client.post("/api/voice/call", json={"name": "voice_list", "arguments": {"engine": "kokoro"}})
            self.assertEqual(call_list.status_code, 200)
            self.assertIn("kokoro", call_list.json()["engines"])

            call_set = client.post("/api/voice/call", json={"name": "voice_set", "arguments": {"voice": "Jason"}})
            self.assertEqual(call_set.status_code, 200)
            self.assertEqual(call_set.json()["active_voice"], "Jason")
            self.assertEqual(fake_svc.settings.voice.magpie_voice, "Jason")


if __name__ == "__main__":
    unittest.main()
