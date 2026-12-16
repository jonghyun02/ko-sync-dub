"""여러 영상을 순서대로 처리합니다. 한 영상이 실패해도 나머지는 계속하고, 마지막에 요약 표를 만듭니다.
영상마다 <out_root>/<영상이름>/ 폴더를 따로 쓰므로 서로 덮어쓰지 않습니다(같은 이름은 _2, _3 을 붙임)."""
import os
from pathlib import Path


def unique_names(paths) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for p in paths:
        stem = Path(str(p)).stem
        seen[stem] = seen.get(stem, 0) + 1
        out.append(stem if seen[stem] == 1 else f"{stem}_{seen[stem]}")
    return out


def _scrub(text):
    tok = os.environ.get("HF_TOKEN")
    return text.replace(tok, "***") if tok and isinstance(text, str) else text


def run_batch(videos, out_root, cfg: dict, df_python=None, runner=None) -> dict:
    if runner is None:
        from .run import run_pipeline as runner
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    items = []
    for video, name in zip(videos, unique_names(videos)):
        try:
            r = runner(video, out_root / name, cfg, df_python=df_python)
            items.append({"name": name, "status": r["status"], "n_segments": r.get("n_segments"),
                          "n_speakers": r.get("n_speakers"), "invariants_ok": r.get("invariants_ok"),
                          "failed_stage": r.get("failed_stage"), "error": _scrub(r.get("error"))})
        except Exception as e:  # noqa: BLE001 - 러너가 던져도 다음 영상은 계속
            items.append({"name": name, "status": "FAILED", "n_segments": None, "n_speakers": None,
                          "invariants_ok": None, "failed_stage": None,
                          "error": _scrub(f"{type(e).__name__}: {e}")})
    n_failed = sum(1 for i in items if i["status"] == "FAILED")
    res = {"items": items, "n_ok": len(items) - n_failed, "n_failed": n_failed, "out_root": str(out_root)}
    (out_root / "batch_summary.md").write_text(render_summary(res), encoding="utf-8")
    return res


def render_summary(res: dict) -> str:
    L = ["# 일괄 처리 요약", "", f"성공 {res['n_ok']} · 실패 {res['n_failed']} (전체 {len(res['items'])})", "",
         "| 영상 | 상태 | 구간 | 화자 | 불변식 | 중단 단계 | 오류 |", "|---|---|---|---|---|---|---|"]
    for i in res["items"]:
        inv = {True: "통과", False: "실패", None: "-"}[i["invariants_ok"]]
        L.append(f"| {i['name']} | {i['status']} | {i['n_segments'] if i['n_segments'] is not None else '-'} | "
                 f"{i['n_speakers'] if i['n_speakers'] is not None else '-'} | {inv} | "
                 f"{i['failed_stage'] or '-'} | {(i['error'] or '').replace('|', '/')} |")
    return "\n".join(L) + "\n"
