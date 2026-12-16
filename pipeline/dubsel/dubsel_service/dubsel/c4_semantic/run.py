"""C4 실행: work/c2_candidates.json + 03 -> work/c4_qe.json."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from ..common.errors import QE_EMPTY_MT, SchemaError
from ..common.runlog import current_run
from ..io import schemas
from .qe_port import QEPort

SCHEMA = "pstts.c4_qe.v1"


def _load(path, model_cls):
    data = schemas.load_json_file(path)
    model, problems = schemas.validate_data(data, model_cls)
    if model is None:
        raise SchemaError(f"{path}: " + "; ".join(problems))
    return model


def _load_cache(out_path: Path, model_name: str) -> dict:
    """기존 출력 파일에서 같은 model 의 (src, mt) -> q 를 읽습니다. 파일이 없거나 깨지면 빈 캐시."""
    try:
        data = json.loads(Path(out_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("model") != model_name:
        return {}
    cache = {}
    for it in data.get("items", []):
        try:
            if it.get("q") is not None:
                cache[(it["src"], it["mt"])] = float(it["q"])
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return cache


def run_qe(candidates_path, analysis_path, out_path, cfg, qe: Optional[QEPort] = None, *,
           labse_scorer=None) -> dict:
    """클립 전체를 한 번에 배치 처리(같은 (model, src, mt)는 캐시 재사용). 쓴 내용(dict)과 '_stats'를 돌려줍니다."""
    rc = current_run()
    cands = _load(candidates_path, schemas.C2CandidatesFile)
    ana = _load(analysis_path, schemas.AnalysisFile)
    if cands.clip_id != ana.clip_id:
        raise SchemaError(f"clip_id 불일치: 후보 {cands.clip_id} / 분석 {ana.clip_id}")
    src_of = {s.seg_id: s.text_en for s in ana.segments}

    if qe is None:
        from .cometkiwi import CometKiwiQE
        qe = CometKiwiQE(cfg)
    model_name = qe.model_name or str(cfg.c4.model)

    rows = []  # (seg_id, cand_id, src, mt)
    for it in cands.items:
        if it.seg_id not in src_of:
            raise SchemaError(f"분석 파일에 없는 seg_id: {it.seg_id}")
        for c in it.candidates:
            rows.append((it.seg_id, c.cand_id, src_of[it.seg_id], c.text))

    cache = _load_cache(Path(out_path), model_name)
    todo, seen = [], set()
    for _, _, src, mt in rows:
        key = (src, mt)
        if key not in cache and key not in seen and mt.strip():
            seen.add(key)
            todo.append(key)
    n_unique = len({(s, m) for _, _, s, m in rows if m.strip()})
    if todo:
        scores = qe.score_batch(todo)
        for key, q in zip(todo, scores):
            cache[key] = q

    items = []
    for seg_id, cand_id, src, mt in rows:
        if rc is not None:
            with rc.item(seg_id=seg_id, cand_id=cand_id, src=src[:60], mt=mt[:60]):
                q = cache.get((src, mt))
                if not mt.strip():
                    rc.warn(QE_EMPTY_MT, f"{seg_id}/{cand_id} 빈 mt")
        else:
            q = cache.get((src, mt))
        items.append({"seg_id": seg_id, "cand_id": cand_id, "src": src, "mt": mt, "q": q})

    out = {"schema": SCHEMA, "clip_id": cands.clip_id, "model": model_name, "items": items}
    if labse_scorer is not None or bool(cfg.c4.labse_record):
        sims = (labse_scorer or labse_similarity)([(r["src"], r["mt"]) for r in items])
        for r, s in zip(items, sims):
            r["labse"] = s
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if rc is not None:
        rc.write_output("c4_qe.json", out)
    stats = {"n_items": len(items), "n_computed": len(todo), "n_cached": n_unique - len(todo)}
    if rc is not None:
        rc.info("C4 완료: %s", stats)
    return dict(out, _stats=stats)


def labse_similarity(pairs: list[tuple[str, str]]) -> list[Optional[float]]:
    """sentence-transformers LaBSE 코사인 유사도(기록 전용, 게이트에 쓰지 않음)."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/LaBSE")
    srcs = model.encode([s for s, _ in pairs], normalize_embeddings=True)
    mts = model.encode([m for _, m in pairs], normalize_embeddings=True)
    return [None if not m.strip() else float((a * b).sum()) for (_, m), a, b in zip(pairs, srcs, mts)]
