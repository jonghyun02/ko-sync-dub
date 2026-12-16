"""C2 프롬프트 (버전 p1)."""
from __future__ import annotations

from ..common.config import get_default_config

PROMPT_VERSION = "p1"

STYLE_NAMES = {
    "HASIPSHO": "합쇼체(-습니다)",
    "HAEYO": "해요체(-요)",
    "HAE": "해체(반말, -어/-아)",
    "HAERA": "해라체(-다/-라)",
}
STYLE_SAME = "[말투] 기준 번역과 같은 말투"
NONE_TEXT = "없음"
OUTPUT_LINE = '[출력] JSON만 출력: {"candidates": ["...", "..."]}'
FORMAT_RETRY_ADD = "\n[형식 오류] 직전 출력이 올바른 JSON이 아니었다. JSON만 다시 출력한다."

_TEMPLATE = """[역할] 영상 더빙 대본의 한국어 대체 표현을 만든다. 판단·평가는 하지 않는다.
[영어 원문] {text_en}
[기준 번역] {one_best}
{style_line}
[앞 대사] {ctx_prev}   [뒤 대사] {ctx_next}
[조건]
1. 영어 원문의 뜻을 바꾸거나 빼거나 더하지 않는다. 수식어를 임의로 넣지 않는다.
2. 한글 음절 수(공백·문장부호 제외)를 {lo}~{hi}개로 맞춘다.
3. 숫자는 읽는 대로 한글로 쓴다. 영문자·기호·태그(<pause> 등)를 쓰지 않는다.
4. 서로 다른 표현 {n}개를 만든다. 기준 번역과 똑같은 문장은 넣지 않는다.
@@OUT@@"""


def _style_line(ctx) -> str:
    style = getattr(ctx, "target_style", None) or getattr(ctx.translation, "style", None)
    name = STYLE_NAMES.get(style) if style else None
    if name is None:
        return STYLE_SAME
    listener = ctx.translation.listener
    listener_txt = f"청자: {listener}" if listener else "청자: 미상"
    return f"[말투] {name} ({listener_txt}) — 모든 문장의 종결어미를 이 말투로 유지"


def _join_ctx(lines) -> str:
    items = [s for s in (lines or []) if s and s.strip()]
    return " ".join(items) if items else NONE_TEXT


def _fill(ctx, n, extra: str = "") -> str:
    if n is None:
        n = get_default_config().c2.n_candidates
    lo, hi = ctx.target_range
    tr = ctx.translation
    values = {
        "text_en": ctx.analysis.text_en, "one_best": tr.one_best, "style_line": _style_line(ctx),
        "ctx_prev": _join_ctx(tr.ctx_prev), "ctx_next": _join_ctx(tr.ctx_next),
        "lo": str(lo), "hi": str(hi), "n": str(n),
    }
    body = _TEMPLATE
    for k, v in values.items():
        body = body.replace("{" + k + "}", v)
    # 출력 줄은 마지막에 넣습니다(원문 안의 중괄호가 자리표시자 치환에 섞이지 않게)
    return body.replace("@@OUT@@", extra + OUTPUT_LINE)


def build_prompt(ctx, n=None) -> str:
    """프롬프트 p1 본문. n 이 없으면 cfg.c2.n_candidates."""
    return _fill(ctx, n)


def _direction(ds: int) -> str:
    if ds > 0:
        return "줄이기"
    if ds < 0:
        return "늘리기"
    return "유지"


def build_reprompt(ctx, feedback, n=None) -> str:
    """p1 + 재의역 추가문([출력] 줄 바로 앞). feedback = (chunk_texts, Δs 목록)."""
    chunk_texts, deltas = feedback
    if len(chunk_texts) != len(deltas):
        raise ValueError(f"feedback 길이 불일치: 덩어리 {len(chunk_texts)}개, Δs {len(deltas)}개")
    lines = ["[이전 후보의 문제] 아래 문장을 원문 쉼 위치에 맞춰 나눈 결과, 부분별 길이가 맞지 않았다.",
             "  " + " / ".join(chunk_texts)]
    for k, ds in enumerate(deltas, start=1):
        ds = int(ds)
        lines.append(f"  {k}번째 부분: 약 {abs(ds)}음절 {_direction(ds)}")
    lines.append('위 문제를 고친 표현을 만든다. 출력에는 " / "를 넣지 않는다.')
    return _fill(ctx, n, extra="\n".join(lines) + "\n")
