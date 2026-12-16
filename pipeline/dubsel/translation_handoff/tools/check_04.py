# -*- coding: utf-8 -*-
"""번역 결과(04_translation.json)가 팀 계약서와 칸 정보(음절 범위)를 지키는지 확인합니다.
사용법:  python check_04.py <01_asr_slot.json> <04_translation.json>
파이썬 기본 기능만 씁니다(설치할 것 없음). 파일을 고치지 않고 결과만 보여 줍니다."""
import json, re, sys

ALLOWED = re.compile(r"^[가-힣\s.,?!…~·\"'()\-]+$")

def syl(t):
    return len(re.findall(r"[가-힣]", t))

def load_04(path):
    d = json.load(open(path, encoding="utf-8"))
    if isinstance(d, dict) and "items" in d:
        return {it["seg_id"]: it.get("text_ko", "") for it in d["items"]}
    if isinstance(d, list):  # 팀 번역 코드가 내보내는 줄 목록 형태도 받음
        return {r["seg_id"]: r.get("translation_ko") or r.get("translated_ko") or "" for r in d}
    raise SystemExit("04 파일 형식을 알 수 없음: items[] 또는 줄 목록이어야 함")

def main(slot_path, tr_path):
    segs = json.load(open(slot_path, encoding="utf-8"))["segments"]
    tr = load_04(tr_path)
    bad_contract, out_range = 0, 0
    print(f"{'구간':6} {'범위':>9} {'번역':>4}  판정  번역문")
    for s in segs:
        sid, h = s["seg_id"], s["slot"]
        t = tr.get(sid)
        if t is None:
            print(f"{sid:6} {'':>9} {'':>4}  빠짐  (번역 없음)"); bad_contract += 1; continue
        n = syl(t)
        probs = []
        if not ALLOWED.match(t or " "): probs.append("허용 안 되는 글자(숫자·영문·기호)")
        if n == 0: probs.append("한글 없음")
        if probs: bad_contract += 1
        rng = f"{h['syl_min']}~{h['syl_max']}"
        if n < h["syl_min"]: tag = "짧음"; out_range += 1
        elif n > h["syl_max"]: tag = "김"; out_range += 1
        else: tag = "OK"
        print(f"{sid:6} {rng:>9} {n:>4}  {tag:4}  {t}" + (f"   <- {', '.join(probs)}" if probs else ""))
    extra = set(tr) - {s["seg_id"] for s in segs}
    if extra: print("01에 없는 구간 번호:", sorted(extra)); bad_contract += len(extra)
    print(f"\n계약 위반 {bad_contract}건, 음절 범위 밖 {out_range}건 / 전체 {len(segs)}구간")

if __name__ == "__main__":
    if len(sys.argv) != 3: raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
