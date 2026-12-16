"""한 번에 실행 — python -m frontend.run --video <영상> --out <폴더> --config configs/frontend.yaml

산출물(<폴더>): 01_asr.json (pstts.asr.v1), vocals_16k.wav, report.md, run.log,
c1_analysis.json, audio/, refs/, reports/. 필수 단계 실패 = 즉시 중단 + FAILED, 가짜 출력·몰래 폴백 없음.
HF_TOKEN 은 환경변수(Colab 셀이 Secrets 에서 넣음)에서만 읽고 어디에도 기록하지 않습니다.
"""
import argparse
import json
import logging
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import soundfile as sf

from . import assemble, handoff_files, io_audio
from .config import load_config
from .report import render_report
from .session import Session

log = logging.getLogger("frontend")
STALE = ("01_asr.json", "01_asr.rejected.json", "vocals_16k.wav", "report.md", "c1_analysis.json",
         "media_info.json", "refs.json", "reports/sep_report.json")


@dataclass
class Ctx:
    video: Path
    run_dir: Path
    cfg: dict
    session: Session
    r: dict = field(default_factory=dict)  # 앞 단계 결과: media, scenes, enh, diar, asr, refs, c1


def default_stages(df_python=None) -> dict:
    """실제 모델 단계. 무거운 import 는 단계 안에서(로컬 테스트·CPU 환경 보호)."""
    def ingest(ctx):
        from . import ingest as m
        return m.run_ingest(ctx.video, ctx.run_dir, ctx.cfg)

    def scenes(ctx):
        from . import scenes as m
        return m.detect_scenes(ctx.run_dir / ctx.r["media"]["paths"]["video"], ctx.cfg,
                               ctx.r["media"]["duration_ms"])

    def enhance(ctx):
        from . import enhance as m
        return m.run_enhance(ctx.run_dir, ctx.cfg, df_python=df_python, session=ctx.session)

    def diarize(ctx):
        from . import diarize as m
        return m.run_diarization(ctx.run_dir, ctx.cfg, session=ctx.session)

    def asr(ctx):
        from . import asr as m
        d = ctx.r["diar"]
        return m.run_asr(ctx.run_dir, ctx.cfg, turns_excl=d["turns_excl"], overlaps=d["overlaps"],
                         duration_ms=ctx.r["media"]["duration_ms"], session=ctx.session)

    def refs(ctx):
        from . import refs as m
        words = [w for g in ctx.r["asr"]["segments"] for w in g["words"]]
        ids = [sp["speaker_id"] for sp in ctx.r["diar"]["speakers"]]
        return m.build_refs(ctx.run_dir, ctx.cfg, ctx.r["diar"]["turns_excl"], ctx.r["diar"]["overlaps"],
                            words, ids)

    def c1(ctx):
        from . import c1 as m
        return m.run_c1(ctx.run_dir, ctx.cfg, ctx.r["asr"]["segments"], session=ctx.session)

    return {"ingest": ingest, "scenes": scenes, "enhance": enhance, "diarize": diarize, "asr": asr,
            "refs": refs, "c1": c1}


def _scrubber():
    tok = os.environ.get("HF_TOKEN")
    return (lambda s: s.replace(tok, "***") if tok and isinstance(s, str) else s)


class _ScrubFilter(logging.Filter):
    def __init__(self, scrub):
        super().__init__()
        self.scrub = scrub

    def filter(self, record):
        record.msg = self.scrub(record.getMessage())
        record.args = ()
        return True


def _audio_sr(path: Path):
    try:
        return int(sf.info(str(path)).samplerate)
    except Exception:  # noqa: BLE001
        return None


def _write_sep_report(out: Path, enh: dict) -> None:
    """S2 직후: 파일에서 mixture / 보컬 / 배경음 파형을 읽어 reports/sep_report.json 을 씁니다.
    보컬 = demucs 보컬(있으면, 배경음과 짝이 맞는 쪽) 아니면 enhanced_48k."""
    a = out / "audio"
    mix, sr = io_audio.read_wav_mono(a / "mixture_48k.wav")
    voc_path = a / "vocals_demucs_48k.wav"
    voc, _ = io_audio.read_wav_mono(voc_path if voc_path.exists() else a / "enhanced_48k.wav")
    bgm = io_audio.read_wav_mono(a / "bgm_48k.wav")[0] if enh.get("bgm_path") else None
    handoff_files.write_sep_report(out, enh, mix, voc, bgm, sr)


def _write_refs_json(out: Path, ctx: Ctx, clip_id: str, segs: list[dict]) -> None:
    handoff_files.write_refs_json(out, clip_id, ctx.r["refs"], ctx.r["diar"]["speakers"],
                                  {s["speaker_id"] for s in segs})


def run_pipeline(video, out_dir, cfg: dict, stages: dict | None = None, df_python=None) -> dict:
    video, out = Path(video), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in STALE:  # 이전 실행의 산출물이 이번 결과로 오인되면 안 됩니다
        (out / name).unlink(missing_ok=True)
    scrub = _scrubber()
    stages = stages or default_stages(df_python=df_python)
    session = Session(out, cfg)
    handler = logging.FileHandler(out / "run.log", mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    handler.addFilter(_ScrubFilter(scrub))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    ctx = Ctx(video, out, cfg, session)
    clip_id = assemble.clip_id_from_path(video)
    info = {"clip_id": clip_id, "video": video.name, "run_id": session.run_id,
            "config_hash": session.config_hash, "enhance_method": cfg["enhance"].get("method", "demucs"),
            "stages": session.stages, "invariants": [], "flags": []}
    failed_stage = error = None
    invariants_ok = None
    try:
        log.info("start %s -> %s", video.name, out)
        with session.stage("S0"):
            ctx.r["media"] = stages["ingest"](ctx)
            handoff_files.write_media_info(out, clip_id, video, ctx.r["media"])
        info["duration_ms"] = ctx.r["media"]["duration_ms"]
        info["flags"] += ctx.r["media"].get("flags", [])
        with session.stage("S1", required=False):
            ctx.r["scenes"] = stages["scenes"](ctx)
        with session.stage("S2"):
            ctx.r["enh"] = stages["enhance"](ctx)
            _write_sep_report(out, ctx.r["enh"])
        info["bgm_path"] = ctx.r["enh"].get("bgm_path")
        with session.stage("S3"):
            ctx.r["diar"] = stages["diarize"](ctx)
        info["device"] = ctx.r["diar"].get("device")
        info["flags"] += ctx.r["diar"].get("flags", [])
        with session.stage("S4"):
            ctx.r["asr"] = stages["asr"](ctx)
        segs = ctx.r["asr"]["segments"]
        with session.stage("S6", required=False):
            ctx.r["refs"] = stages["refs"](ctx)
            for spk, rr in ctx.r["refs"].items():
                info["flags"] += [f"{spk}: {f}" for f in rr.get("flags", [])]
        if cfg.get("c1", {}).get("enabled", True):
            with session.stage("S8", required=False):
                ctx.r["c1"] = stages["c1"](ctx)
                if ctx.r["c1"].get("segments"):
                    from . import c1 as c1m
                    (out / "c1_analysis.json").write_text(
                        json.dumps(c1m.to_analysis_doc(ctx.r["c1"]), ensure_ascii=False, indent=1), encoding="utf-8")
        else:  # 서비스 경로: dubsel 이 03 을 만듭니다. 단계는 건너뛰고 기록만 남깁니다
            session.stages["S8"] = {"status": "SKIPPED", "seconds": 0.0, "required": False,
                                    "error": None}
            log.info("S8 SKIPPED (c1.enabled=false)")
        with session.stage("S9"):  # 01_asr.json 조립 (분리·정제된 16 kHz 음성을 01 파일 옆에 둡니다)
            shutil.copyfile(out / "audio" / "enhanced_16k.wav", out / "vocals_16k.wav")
            doc = assemble.build_asr_v1(clip_id, segs, vocals_path="vocals_16k.wav")
        inv = assemble.check_invariants(doc, ctx.r["media"]["duration_ms"],
                                        vocals_exists=(out / "vocals_16k.wav").exists(),
                                        vocals_sr=_audio_sr(out / "vocals_16k.wav"))
        info["invariants"] = inv
        invariants_ok = all(r["ok"] for r in inv)
        target = "01_asr.json" if invariants_ok else "01_asr.rejected.json"  # 위반 파일을 01 로 내보내지 않음
        (out / target).write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        if invariants_ok:  # 01 이 확정된 뒤에만 refs.json (선택 단계: 실패해도 PARTIAL, 01 은 그대로)
            if "refs" in ctx.r:
                with session.stage("S6j", required=False):
                    _write_refs_json(out, ctx, clip_id, segs)
            else:
                session.stages["S6j"] = {"status": "SKIPPED", "seconds": 0.0, "required": False,
                                         "error": "S6 결과 없음 (refs.json 을 쓰지 않음)"}
        else:  # 불변식 위반: 01 이 확정되지 않았으므로 refs.json 도 쓰지 않습니다. 조용히 빠지지 않게 사유를 남깁니다
            failed_inv = ", ".join(r["id"] for r in inv if not r["ok"])
            session.stages["S6j"] = {"status": "SKIPPED", "seconds": 0.0, "required": False,
                                     "error": f"불변식 위반({failed_inv})으로 01 이 확정되지 않아 건너뜀"}
        words =[w for s in segs for w in s["words"]]
        info.update({
            "segments": segs, "speaker_ids": sorted({s["speaker_id"] for s in segs}),
            "n_speakers": len({s["speaker_id"] for s in segs}), "n_words": len(words),
            "n_unaligned": sum(1 for w in words if not w.get("aligned", True)),
            "unaligned_ratio": assemble.unaligned_ratio(segs),
            "per_seg_unaligned": assemble.per_segment_unaligned(segs)})
    except Exception as e:  # noqa: BLE001
        failed_stage = next((n for n, rec in session.stages.items()
                             if rec["status"] == "FAILED" and rec["required"]), None)
        error = f"{type(e).__name__}: {e}"
        log.error("pipeline stopped at %s: %s", failed_stage, error)
    status = session.final_status()
    if status != "FAILED" and invariants_ok is False:
        status = "FAILED"
    for rec in session.stages.values():
        if rec.get("error"):
            rec["error"] = scrub(rec["error"])
    info.update({"status": status, "failed_stage": failed_stage,
                 "error": scrub(session.stages[failed_stage]["error"]) if failed_stage else None,
                 "load_counts": dict(session.load_counts)})
    session.save_state()
    (out / "report.md").write_text(scrub(render_report(info)), encoding="utf-8")
    log.info("done status=%s", status)
    log.removeHandler(handler)
    handler.close()
    return {"status": status, "failed_stage": failed_stage, "error": info["error"],
            "invariants_ok": invariants_ok, "invariants": info["invariants"],
            "n_segments": len(info.get("segments") or []), "unaligned_ratio": info.get("unaligned_ratio"),
            "n_speakers": info.get("n_speakers"), "out_dir": str(out)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m frontend.run")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "frontend.yaml"))
    ap.add_argument("--df-python", default=os.environ.get("DF_PYTHON", "/opt/df_py311/bin/python"),
                    help="DeepFilterNet 전용 파이썬 (enhance.method 가 df2/both 일 때만 사용)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    res = run_pipeline(a.video, a.out, cfg, stages=default_stages(df_python=a.df_python))
    print(f"[{res['status']}] 구간 {res['n_segments']}개 · 화자 {res['n_speakers']} · "
          f"불변식 {'통과' if res['invariants_ok'] else '실패/미검사'} → {res['out_dir']}/report.md")
    if res["error"]:
        print("오류:", res["error"], file=sys.stderr)
    return 0 if res["status"] in ("SUCCESS", "PARTIAL") else 1


if __name__ == "__main__":
    sys.exit(main())
