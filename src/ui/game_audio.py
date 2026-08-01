from __future__ import annotations

import io
import math
import wave
from typing import Final, Literal

try:
    import pygame
except ImportError:  # pragma: no cover - exercised when the optional game extra is absent
    pygame = None  # type: ignore[assignment]


AudioCue = Literal["door", "warning", "victory", "defeat"]
AUDIO_CUES: Final[tuple[AudioCue, ...]] = ("door", "warning", "victory", "defeat")

_SAMPLE_RATE = 44_100
_SAMPLE_WIDTH = 2
_FADE_SAMPLES = 176  # 4 ms at 44.1 kHz, enough to avoid clicks between cue segments.


def _cue_wav(segments: tuple[tuple[float, float, float], ...]) -> bytes:
    """Render sine-wave segments as a mono, signed 16-bit PCM WAV payload."""

    frames = bytearray()
    for frequency, duration, amplitude in segments:
        sample_count = max(1, int(_SAMPLE_RATE * duration))
        for sample_index in range(sample_count):
            envelope = min(
                1.0,
                (sample_index + 1) / _FADE_SAMPLES,
                (sample_count - sample_index) / _FADE_SAMPLES,
            )
            phase = 2.0 * math.pi * frequency * sample_index / _SAMPLE_RATE
            value = amplitude * envelope * math.sin(phase)
            pcm_sample = max(-1.0, min(1.0, value))
            frames.extend(
                int(pcm_sample * 32_767).to_bytes(
                    _SAMPLE_WIDTH,
                    byteorder="little",
                    signed=True,
                )
            )

    payload = io.BytesIO()
    with wave.open(payload, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(_SAMPLE_WIDTH)
        wav_file.setframerate(_SAMPLE_RATE)
        wav_file.writeframes(frames)
    return payload.getvalue()


_CUE_WAVS: Final[dict[AudioCue, bytes]] = {
    "door": _cue_wav(
        (
            (155.0, 0.08, 0.34),
            (103.0, 0.13, 0.30),
            (68.0, 0.17, 0.24),
        )
    ),
    "warning": _cue_wav(
        (
            (880.0, 0.10, 0.27),
            (0.0, 0.055, 0.0),
            (880.0, 0.10, 0.27),
        )
    ),
    "victory": _cue_wav(
        (
            (440.0, 0.10, 0.24),
            (554.37, 0.10, 0.24),
            (659.25, 0.18, 0.27),
        )
    ),
    "defeat": _cue_wav(
        (
            (329.63, 0.14, 0.25),
            (246.94, 0.16, 0.23),
            (164.81, 0.22, 0.21),
        )
    ),
}


class GameAudio:
    """Play short procedural cues without making audio a runtime requirement."""

    def __init__(self, *, enabled: bool = True) -> None:
        self._enabled = False
        self._closed = False
        self._owns_mixer = False
        self._sounds: dict[AudioCue, object] = {}

        if not enabled or pygame is None:
            return

        try:
            if pygame.mixer.get_init() is None:
                pygame.mixer.init()
                self._owns_mixer = True
            self._sounds = {
                cue: pygame.mixer.Sound(file=io.BytesIO(wav_payload))
                for cue, wav_payload in _CUE_WAVS.items()
            }
        except Exception:
            self._release_audio()
            return

        self._enabled = True

    @property
    def enabled(self) -> bool:
        """Whether this instance can currently play cues."""

        return self._enabled and not self._closed

    def play(self, cue: AudioCue | str) -> None:
        """Play a known cue; disabled instances and unknown names are no-ops."""

        if not self.enabled:
            return

        sound = self._sounds.get(cue)  # type: ignore[arg-type]
        if sound is None:
            return

        try:
            sound.play()  # type: ignore[attr-defined]
        except Exception:
            # Audio devices can disappear while the game is running. Rendering and
            # gameplay must continue even when a sound can no longer be played.
            self._enabled = False

    def close(self) -> None:
        """Stop owned sounds and release a mixer initialized by this instance."""

        if self._closed:
            return
        self._closed = True
        self._enabled = False
        self._release_audio()

    def _release_audio(self) -> None:
        for sound in self._sounds.values():
            try:
                sound.stop()  # type: ignore[attr-defined]
            except Exception:
                pass
        self._sounds.clear()

        if self._owns_mixer and pygame is not None:
            try:
                pygame.mixer.quit()
            except Exception:
                pass
            finally:
                self._owns_mixer = False
