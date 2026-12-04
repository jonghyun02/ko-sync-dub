"""Test stub for ChatterboxMultilingualTTS: same call signature, fake audio (tone bursts with silent padding)."""
import logging
import os

import numpy as np

_log = logging.getLogger("chatterbox.models.t3.inference.alignment_stream_analyzer")
_calls = {}

SUPPORTED_LANGUAGES = {"en": "English", "ko": "Korean"}


class _T:
    def __init__(self, a):
        self.a = a

    def squeeze(self, i):
        return _T(self.a[0] if self.a.ndim == 2 else self.a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class ChatterboxMultilingualTTS:
    sr = 24000

    @classmethod
    def from_pretrained(cls, device):
        print("FAKE chatterbox on", device)
        return cls()

    def prepare_conditionals(self, wav_fpath, exaggeration=0.5):
        assert os.path.getsize(wav_fpath) > 100000, wav_fpath

    def generate(self, text, language_id, audio_prompt_path=None, exaggeration=0.5, cfg_weight=0.5,
                 temperature=0.8, repetition_penalty=2.0, min_p=0.05, top_p=1.0):
        assert language_id in SUPPORTED_LANGUAGES, language_id
        # retry-path test: "마라톤" is cut short on the 1st call; "반비례" is always cut short
        n = _calls[text] = _calls.get(text, 0) + 1
        if ("마라톤" in text and n == 1) or "반비례" in text:
            _log.warning("forcing EOS token, long_tail=False, alignment_repetition=False, token_repetition=True")
            t = np.arange(int(0.4 * self.sr)) / self.sr
            return _T((0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)[None, :])
        hangul = sum(1 for ch in text if "가" <= ch <= "힣")
        d = 0.16 * hangul + 0.2 if language_id == "ko" else 0.065 * len(text) + 0.2
        t = np.arange(int(d * self.sr)) / self.sr
        f0 = 220 if language_id == "ko" else 330
        sig = 0.3 * np.sin(2 * np.pi * f0 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))
        pad = np.zeros(int(0.3 * self.sr))
        return _T(np.concatenate([pad, sig, pad]).astype(np.float32)[None, :])
