from __future__ import annotations

import io
import unittest
import wave
from unittest.mock import patch

from src.ui import game_audio
from src.ui.game_audio import AUDIO_CUES, GameAudio


class _FakeSound:
    def __init__(self, payload: io.BytesIO) -> None:
        self.play_calls = 0
        self.stop_calls = 0
        with wave.open(payload, "rb") as wav_file:
            self.channels = wav_file.getnchannels()
            self.sample_width = wav_file.getsampwidth()
            self.sample_rate = wav_file.getframerate()
            self.frames = wav_file.getnframes()

    def play(self) -> None:
        self.play_calls += 1

    def stop(self) -> None:
        self.stop_calls += 1


class _FakeMixer:
    def __init__(self, *, initialized: bool = False, fail_init: bool = False) -> None:
        self.initialized = initialized
        self.fail_init = fail_init
        self.init_calls = 0
        self.quit_calls = 0
        self.sounds: dict[str, _FakeSound] = {}

    def get_init(self) -> object | None:
        return object() if self.initialized else None

    def init(self) -> None:
        self.init_calls += 1
        if self.fail_init:
            raise OSError("no audio device")
        self.initialized = True

    def Sound(self, *, file: io.BytesIO) -> _FakeSound:
        sound = _FakeSound(file)
        self.sounds[f"sound-{len(self.sounds)}"] = sound
        return sound

    def quit(self) -> None:
        self.quit_calls += 1
        self.initialized = False


class _FakePygame:
    def __init__(self, mixer: _FakeMixer) -> None:
        self.mixer = mixer


class GameAudioTests(unittest.TestCase):
    def test_cues_are_short_mono_16_bit_pcm_wavs(self) -> None:
        self.assertEqual(tuple(_CUES := game_audio._CUE_WAVS), AUDIO_CUES)

        for cue in AUDIO_CUES:
            with self.subTest(cue=cue), wave.open(io.BytesIO(_CUES[cue]), "rb") as wav_file:
                self.assertEqual(wav_file.getnchannels(), 1)
                self.assertEqual(wav_file.getsampwidth(), 2)
                self.assertEqual(wav_file.getframerate(), 44_100)
                self.assertGreater(wav_file.getnframes(), 0)
                self.assertLess(wav_file.getnframes(), 44_100)

    def test_disabled_audio_is_a_no_op(self) -> None:
        mixer = _FakeMixer()
        with patch.object(game_audio, "pygame", _FakePygame(mixer)):
            audio = GameAudio(enabled=False)
            audio.play("door")
            audio.close()

        self.assertFalse(audio.enabled)
        self.assertEqual(mixer.init_calls, 0)
        self.assertEqual(mixer.quit_calls, 0)

    def test_audio_loads_from_memory_and_close_releases_owned_mixer(self) -> None:
        mixer = _FakeMixer()
        with patch.object(game_audio, "pygame", _FakePygame(mixer)):
            audio = GameAudio()
            audio.play("door")
            audio.play("unknown")

            self.assertTrue(audio.enabled)
            self.assertEqual(mixer.init_calls, 1)
            self.assertEqual(len(mixer.sounds), len(AUDIO_CUES))
            self.assertEqual(sum(sound.play_calls for sound in mixer.sounds.values()), 1)

            audio.close()
            audio.close()

        self.assertFalse(audio.enabled)
        self.assertEqual(mixer.quit_calls, 1)
        self.assertTrue(all(sound.stop_calls == 1 for sound in mixer.sounds.values()))

    def test_existing_mixer_is_not_quit_by_close(self) -> None:
        mixer = _FakeMixer(initialized=True)
        with patch.object(game_audio, "pygame", _FakePygame(mixer)):
            audio = GameAudio()
            audio.close()

        self.assertEqual(mixer.init_calls, 0)
        self.assertEqual(mixer.quit_calls, 0)

    def test_audio_device_failure_disables_audio_without_raising(self) -> None:
        mixer = _FakeMixer(fail_init=True)
        with patch.object(game_audio, "pygame", _FakePygame(mixer)):
            audio = GameAudio()
            audio.play("warning")
            audio.close()

        self.assertFalse(audio.enabled)
        self.assertEqual(mixer.init_calls, 1)


if __name__ == "__main__":
    unittest.main()
