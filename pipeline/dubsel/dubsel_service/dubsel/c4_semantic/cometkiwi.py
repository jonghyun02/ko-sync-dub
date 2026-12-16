"""CometKiwi 실제 구현 (unbabel-comet)."""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Callable, Optional

from ..common.errors import DubselError, QE_EMPTY_MT
from ..common.runlog import current_run
from .qe_port import QEPort

log = logging.getLogger("dubsel")

E_NO_TOKEN = "QE_NO_TOKEN"
E_NO_CONSENT = "QE_NO_CONSENT"
E_NETWORK = "QE_NETWORK"
E_LOAD = "QE_LOAD_FAILED"


class QELoadError(DubselError):
    """모델 다운로드·로드 실패. code 로 원인을 구분합니다(NO_TOKEN / NO_CONSENT / NETWORK / LOAD_FAILED)."""


def load_dotenv_token() -> None:
    """환경변수에 HF_TOKEN 이 없으면 저장소 루트 .env 에서 읽습니다(값은 출력하지 않습니다)."""
    if os.environ.get("HF_TOKEN"):
        return
    p = Path(__file__).resolve().parents[2] / ".env"
    try:
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("HF_TOKEN="):
                val = line.split("=", 1)[1].strip().strip("\"'")
                if val:
                    os.environ["HF_TOKEN"] = val
                    return
    except OSError:
        pass


def classify_load_error(exc: BaseException, has_token: bool) -> QELoadError:
    """예외 문자열로 원인을 추정합니다."""
    text = f"{type(exc).__name__}: {exc}"
    low = text.lower()
    if any(k in low for k in ("gated", "403", "access to model", "restricted", "agree", "accept")):
        return QELoadError("모델 사용 동의가 안 된 것으로 보입니다. Hugging Face 모델 페이지에서 라이선스에 동의하세요: " + text,
                           code=E_NO_CONSENT)
    if any(k in low for k in ("connection", "timeout", "timed out", "network", "resolve", "offline", "ssl")):
        return QELoadError("네트워크 오류로 모델을 받지 못했습니다: " + text, code=E_NETWORK)
    if not has_token or any(k in low for k in ("401", "unauthorized", "invalid token", "token")):
        return QELoadError("HF_TOKEN 이 없거나 유효하지 않습니다(환경변수 HF_TOKEN 설정 필요): " + text, code=E_NO_TOKEN)
    return QELoadError("모델 로드 실패: " + text, code=E_LOAD)


def is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"


def _warn(code: str, msg: str) -> None:
    rc = current_run()
    if rc is not None:
        rc.warn(code, msg)
    else:
        log.warning("%s %s", code, msg)


def _default_loader(model_name: str):
    from comet import download_model, load_from_checkpoint
    path = download_model(model_name)
    return load_from_checkpoint(path)


class CometKiwiQE(QEPort):
    """unbabel-comet 기반. 모델 cfg.c4.model. 로드는 첫 사용 때(지연). 실패해도 Mock 으로 대체하지 않습니다."""

    is_mock = False

    def __init__(self, cfg, loader: Optional[Callable[[str], object]] = None):
        self.model_name = str(cfg.c4.model)
        self.batch_size = int(cfg.c4.batch_size)
        self.gpus = int(cfg.c4.gpus)
        self._loader = loader or _default_loader
        self._model = None
        self.device_used: Optional[str] = None
        self.last_batch_size: Optional[int] = None
        self.ms_per_pair: Optional[float] = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        load_dotenv_token()
        has_token = bool(os.environ.get("HF_TOKEN"))
        try:
            self._model = self._loader(self.model_name)
        except QELoadError:
            raise
        except Exception as e:  # noqa: BLE001 - 원인 분류 후 다시 던집니다
            raise classify_load_error(e, has_token) from e
        return self._model

    def _predict(self, model, samples: list[dict]) -> list[float]:
        """OOM 이면 배치를 절반씩 줄여 1 까지, 그래도 실패하면 CPU(gpus=0)로 재시도(경고)."""
        gpus = self.gpus
        if gpus > 0:
            try:
                import torch
                if not torch.cuda.is_available():
                    _warn("QE_NO_GPU", "CUDA GPU 가 없어 CPU 로 실행")
                    gpus = 0
            except Exception:  # noqa: BLE001
                gpus = 0
        bs = max(1, min(self.batch_size, len(samples)))
        while True:
            try:
                out = model.predict(samples, batch_size=bs, gpus=gpus, progress_bar=False)
                self.device_used = "gpu" if gpus > 0 else "cpu"
                self.last_batch_size = bs
                return [float(s) for s in out.scores]
            except Exception as e:  # noqa: BLE001
                if not is_oom(e):
                    raise
                if bs > 1:
                    nbs = max(1, bs // 2)
                    _warn("QE_OOM_RETRY", f"메모리 부족: 배치 {bs} -> {nbs} 로 재시도")
                    bs = nbs
                elif gpus > 0:
                    _warn("QE_OOM_CPU", "배치 1 에서도 메모리 부족: CPU 로 재시도")
                    gpus = 0
                else:
                    raise

    def score_batch(self, pairs: list[tuple[str, str]]) -> list[Optional[float]]:
        result: list[Optional[float]] = [None] * len(pairs)
        idx, samples = [], []
        for i, (src, mt) in enumerate(pairs):
            if not (mt or "").strip():
                _warn(QE_EMPTY_MT, f"빈 mt: src={src[:40]!r}")
                continue
            idx.append(i)
            samples.append({"src": src, "mt": mt})
        if not samples:
            return result
        model = self._ensure_model()
        t0 = time.perf_counter()
        scores = self._predict(model, samples)
        self.ms_per_pair = (time.perf_counter() - t0) * 1000.0 / len(samples)
        if len(scores) != len(samples):
            raise DubselError(f"QE 점수 개수 불일치: 입력 {len(samples)} / 출력 {len(scores)}", code=E_LOAD)
        for i, s in zip(idx, scores):
            result[i] = s
        return result
