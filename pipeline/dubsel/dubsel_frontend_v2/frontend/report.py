"""report.md (한국어). 모든 숫자는 실행 결과에서 계산한 값입니다(고정 문구 없음)."""

NOT_BUILT = [
    "S5 겹침 분리 (separate.enabled=false, 미구현)",
    "S7 시각 메타 / meta_lip.json / w_lip (T10 미착수)",
    "S9 보정 모델 (calibration.json 미생성)",
    "화자쌍 참조 임베딩 코사인 표 (미구현)",
]


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def render_report(info: dict) -> str:
    L = []
    a = L.append
    a(f"# 전단 v2 실행 리포트 — {info['clip_id']}")
    a("")
    a(f"- 최종 상태: **{info['status']}**")
    if info.get("failed_stage"):
        a(f"- 중단된 단계: **{info['failed_stage']}** — {info.get('error', '')}")
    a(f"- run_id: {info['run_id']} | config_hash: {info['config_hash']}")
    a(f"- 입력 영상: {info['video']} | 길이: {info.get('duration_ms', '?')} ms | 장치: {info.get('device', '?')}")
    a(f"- 분리/정제 방식(enhance.method): {info.get('enhance_method', '?')}")
    if info.get("bgm_path"):
        a(f"- 배경음 스템(최종 리믹스용): {info['bgm_path']}")
    a("")
    a("## 단계")
    a("")
    a("| 단계 | 상태 | 필수 | 시간(초) | 오류 |")
    a("|---|---|---|---|---|")
    for name, rec in info["stages"].items():
        a(f"| {name} | {rec['status']} | {'예' if rec['required'] else '아니오'} | {rec['seconds']} | "
          f"{(rec.get('error') or '').replace('|', '/')} |")
    a("")
    if info.get("segments") is not None:
        segs = info["segments"]
        a("## 결과 요약")
        a("")
        a(f"- 구간 수: {len(segs)}")
        a(f"- 화자 수: {info['n_speakers']} (구간 기준: {', '.join(info['speaker_ids']) or '-'})")
        a(f"- 단어 수: {info['n_words']}")
        a(f"- 미정렬 단어 비율: {_pct(info['unaligned_ratio'])} "
          f"({info['n_unaligned']}/{info['n_words']}, 보간으로 시간을 채운 단어)")
        worst = sorted(info["per_seg_unaligned"].items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        if worst and worst[0][1] > 0:
            a("- 미정렬 비율이 높은 구간: " + ", ".join(f"{k} {_pct(v)}" for k, v in worst if v > 0))
        a("")
        a("| seg_id | 화자 | 시작(ms) | 끝(ms) | 단어 | 미정렬 | 문장 |")
        a("|---|---|---|---|---|---|---|")
        for s in segs:
            a(f"| {s['seg_id']} | {s['speaker_id']} | {s['start_ms']} | {s['end_ms']} | {len(s['words'])} | "
              f"{_pct(info['per_seg_unaligned'][s['seg_id']])} | {s['text'].replace('|', '/')} |")
        a("")
    a("## 불변식 검사")
    a("")
    a("| ID | 내용 | 결과 | 상세 |")
    a("|---|---|---|---|")
    for r in info.get("invariants", []):
        a(f"| {r['id']} | {r['name']} | {'통과' if r['ok'] else '실패'} | {r['detail']} |")
    if not info.get("invariants"):
        a("| - | (검사하지 못함: 앞 단계 실패) | - | - |")
    a("")
    if info.get("flags"):
        a("## 플래그")
        a("")
        for f in info["flags"]:
            a(f"- {f}")
        a("")
    a("## 모델 로드 횟수")
    a("")
    a(f"{info.get('load_counts', {})}")
    a("")
    if info.get("ha_v1_check"):
        a("## dubsel 호환 검증")
        a("")
        a(info["ha_v1_check"])
        a("")
    a("## 미구현 / 미확인")
    a("")
    for n in NOT_BUILT:
        a(f"- {n}")
    return "\n".join(L) + "\n"
