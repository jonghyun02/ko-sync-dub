"""쉼 투영.

후보 문장을 영어 쉼 위치에 맞춰 덩어리로 나눕니다. 어절 수 W < 덩어리 수 K 이면 영어 쉼을 병합합니다.
DP 는 O(K·W^2). 계수(syl, phon)는 문장 전체에 G2P 를 한 번 적용한 어절별 값의 누적합으로 구합니다
(G2P 는 어절 수를 유지하므로 어절별 phon 이 정의됩니다. 받침이 다음 어절 초성으로 넘어가는 연음은
phon 합을 바꾸지 않습니다).
"""
from __future__ import annotations

import itertools
import math
import sys
from typing import Optional

from ...common.types import FrameToken, Projection
from ...units.count import phon_ko, syl_ko

_LN_FLOOR = math.log(sys.float_info.min)  # D̂ <= 0 일 때 ln ρ 를 유한값으로 막는 수치 보호(설정값 아님)


# ---------------------------------------------------------------- 영어 쪽 덩어리(병합 포함)
def _pauses(analysis) -> list[int]:
    ch = analysis.chunks
    return [int(ch[k].pause_after_ms) for k in range(len(ch) - 1)]


def merge_order(pauses: list[int]) -> list[int]:
    """병합 순서: 가장 짧은 쉼부터, 같으면 앞쪽. -> 쉼 번호(원래 번호) 목록."""
    return sorted(range(len(pauses)), key=lambda i: (pauses[i], i))


def chunk_groups(n_chunks: int, merged_pauses) -> list[list[int]]:
    """원래 덩어리 번호를 병합 결과 덩어리 단위로 묶습니다. 쉼 i 가 병합되면 덩어리 i 와 i+1 이 한 묶음."""
    merged = set(merged_pauses)
    groups: list[list[int]] = []
    cur: list[int] = []
    for k in range(n_chunks):
        cur.append(k)
        if k not in merged:  # 쉼 k(덩어리 k 뒤)가 병합되지 않았거나 마지막
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


def english_layout(analysis, n_words: int) -> tuple[list[int], list[list], list[int]]:
    """-> (chunk_target_ms, en_frames, merged_pauses). W < K 이면 쉼을 병합합니다."""
    chunks = analysis.chunks
    n = len(chunks)
    if n == 0:
        raise ValueError(f"seg {analysis.seg_id}: 영어 덩어리가 없다")
    pauses = _pauses(analysis)
    order = merge_order(pauses)
    merged: list[int] = []
    while n - len(merged) > max(n_words, 1):
        merged.append(order[len(merged)])
    merged.sort()
    targets: list[int] = []
    frames: list[list] = []
    for grp in chunk_groups(n, merged):
        tgt = 0
        fr: list = []
        for pos, k in enumerate(grp):
            c = chunks[k]
            tgt += int(c.target_ms)
            fr.extend(c.frames)
            if pos < len(grp) - 1:  # 병합된 쉼: 영어 시간축에서 S
                p = int(c.pause_after_ms)
                tgt += p
                fr.append((FrameToken("S"), p // 10))
        targets.append(tgt)
        frames.append(fr)
    return targets, frames, merged


# ---------------------------------------------------------------- 어절 정보
class _Words:
    """어절별 계수 누적합과 경계 비용(awk)."""

    def __init__(self, cand_text: str, morph, g2p, cfg):
        self.words = cand_text.split()
        w = len(self.words)
        pron = g2p.pronounce(cand_text) if g2p is not None else cand_text
        pw = pron.split()
        if len(pw) != w:  # G2P 가 어절 수를 바꾸면 어절마다 따로 적용
            pw = [g2p.pronounce(x) for x in self.words]
        syl = [syl_ko(x, cfg) for x in self.words]
        phon = [phon_ko(p, cfg) for p in pw]
        self.cs = [0]
        self.cp = [0]
        for s, p in zip(syl, phon):
            self.cs.append(self.cs[-1] + s)
            self.cp.append(self.cp[-1] + p)
        tags = morph.eojeol_last_tags(cand_text) if morph is not None else []
        self.ends_comma = [x.endswith(",") for x in self.words]
        self.is_ec = [(i < len(tags) and tags[i] == "EC") for i in range(w)]

    def awk(self, m: int) -> int:
        """어절 m(1부터) 뒤 경계의 비용 계수: 쉼표로 끝나거나 EC 이면 0, 아니면 1."""
        return 0 if (self.ends_comma[m - 1] or self.is_ec[m - 1]) else 1

    def d_hat(self, a: int, b: int, coef_ko) -> float:
        """어절 [a, b) 의 예측 한국어 길이(ms)."""
        return coef_ko[0] * (self.cs[b] - self.cs[a]) + coef_ko[1] * (self.cp[b] - self.cp[a])


def safe_ln(rho: float) -> float:
    """ln ρ. ρ <= 0(한글 음절 없음)이면 유한한 큰 음수로 막습니다."""
    return math.log(rho) if rho > 0 else _LN_FLOOR


def _ln_rho(d_hat: float, target_ms: int, tau: float) -> float:
    return safe_ln(tau * d_hat / target_ms)


# ---------------------------------------------------------------- 비용
def boundary_cost(wd: _Words, targets: list[int], tau: float, coef_ko, lam: float,
                  boundaries: tuple[int, ...]) -> tuple[float, int]:
    """경계 튜플(각 덩어리의 누적 어절 수, 마지막 제외)의 (비용, awk 합)."""
    edges = [0, *boundaries, len(wd.words)]
    cost = 0.0
    awk_sum = 0
    for k in range(len(edges) - 1):
        ln = _ln_rho(wd.d_hat(edges[k], edges[k + 1], coef_ko), targets[k], tau)
        cost += ln * ln
        if k < len(edges) - 2:
            awk_sum += wd.awk(edges[k + 1])
    return cost + lam * awk_sum, awk_sum


def _better(a, b, eps: float) -> bool:
    """a=(cost, awk, bounds) 가 b 보다 나은가. 비용 차 < eps 면 awk 합 -> 경계 사전순."""
    if abs(a[0] - b[0]) < eps:
        return (a[1], a[2]) < (b[1], b[2])
    return a[0] < b[0]


def _dp(wd: _Words, targets: list[int], tau: float, coef_ko, lam: float, eps: float):
    W = len(wd.words)
    K = len(targets)
    # best[k][i]: 앞 k 개 덩어리가 어절 i 개를 덮을 때의 (비용, awk 합, 경계 튜플)
    best: list[dict] = [dict() for _ in range(K + 1)]
    best[0][0] = (0.0, 0, ())
    for k in range(1, K + 1):
        lo = k
        hi = W - (K - k)
        for i in range(lo, hi + 1):
            cur = None
            for m in range(k - 1, i):
                prev = best[k - 1].get(m)
                if prev is None:
                    continue
                ln = _ln_rho(wd.d_hat(m, i, coef_ko), targets[k - 1], tau)
                if k > 1:
                    a = wd.awk(m)
                    cost = prev[0] + ln * ln + lam * a
                    cand = (cost, prev[1] + a, prev[2] + (m,))
                else:
                    cand = (ln * ln, 0, ())
                if cur is None or _better(cand, cur, eps):
                    cur = cand
            if cur is not None:
                best[k][i] = cur
    return best[K][W]


def project(cand_text: str, ctx, morph, g2p, cfg) -> Projection:
    """후보 문장을 영어 쉼 위치에 맞춰 나눕니다(DP, O(K*W^2))."""
    if not isinstance(cand_text, str):
        raise TypeError(f"cand_text 는 str 이어야 한다: {type(cand_text).__name__}")
    words = cand_text.split()
    if not words:
        raise ValueError("빈 후보 문장은 투영할 수 없다")
    analysis = ctx.analysis
    tau = float(ctx.tau)
    coef_ko = tuple(ctx.calib.coef["ko"])
    coef_ko_a_b = (float(coef_ko[0]), float(coef_ko[1]))
    lam = float(cfg.p2["lambda"])
    eps = float(cfg.p2.eps)

    targets, en_frames, merged = english_layout(analysis, len(words))
    K = len(targets)
    wd = _Words(cand_text, morph, g2p, cfg)
    if K == 1:
        bounds: tuple[int, ...] = ()
        cost, awk_sum = boundary_cost(wd, targets, tau, coef_ko_a_b, lam, bounds)
    else:
        cost, awk_sum, bounds = _dp(wd, targets, tau, coef_ko_a_b, lam, eps)
    edges = [0, *bounds, len(words)]
    texts: list[str] = []
    d_hat: list[float] = []
    rho: list[float] = []
    rho_tts: list[float] = []
    for k in range(K):
        a, b = edges[k], edges[k + 1]
        texts.append(" ".join(words[a:b]))
        d = wd.d_hat(a, b, coef_ko_a_b)
        d_hat.append(d)
        rho_tts.append(d / targets[k])
        rho.append(tau * d / targets[k])
    return Projection(boundaries=tuple(bounds), chunk_texts=texts, d_hat_ko_ms=d_hat, rho=rho, rho_tts=rho_tts,
                      cost=cost, awk_sum=awk_sum, merged_pauses=list(merged), chunk_target_ms=list(targets),
                      en_frames_merged=en_frames)


def all_boundary_costs(cand_text: str, ctx, morph, g2p, cfg) -> dict:
    """가능한 모든 경계 튜플 -> (비용, awk 합). 디버그·시험용(병합 후 덩어리 수 기준)."""
    words = cand_text.split()
    targets, _fr, _m = english_layout(ctx.analysis, len(words))
    K = len(targets)
    wd = _Words(cand_text, morph, g2p, cfg)
    coef = (float(ctx.calib.coef["ko"][0]), float(ctx.calib.coef["ko"][1]))
    lam = float(cfg.p2["lambda"])
    out = {}
    for b in itertools.combinations(range(1, len(words)), K - 1):
        out[b] = boundary_cost(wd, targets, float(ctx.tau), coef, lam, b)
    return out


def merged_w_lip(ctx, projection: Optional[Projection]) -> list[float]:
    """원래 덩어리별 w_lip 을 투영의 덩어리 단위로 맞춥니다(병합 시 target 가중 평균).

    ctx.w_lip 길이는 1(전체 공통) 또는 원래 덩어리 수여야 합니다.
    """
    n = len(ctx.analysis.chunks)
    w = list(ctx.w_lip)
    if len(w) == 1:
        w = w * n
    if len(w) != n:
        raise ValueError(f"w_lip 길이 {len(w)} 가 덩어리 수 {n} 와 다르다")
    if projection is None or not projection.merged_pauses:
        return [float(x) for x in w]
    out = []
    for grp in chunk_groups(n, projection.merged_pauses):
        tot = sum(ctx.analysis.chunks[k].target_ms for k in grp)
        out.append(sum(w[k] * ctx.analysis.chunks[k].target_ms for k in grp) / tot)
    return out
