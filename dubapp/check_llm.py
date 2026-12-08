r"""Colab 에 띄운 vLLM(Gemma 4) 서버를 데스크톱에서 점검한다.

  D:\project\ko-sync-dub\dubpipe\.venv\Scripts\python.exe check_llm.py [llm.json]

점검 항목(하나라도 FAIL 이면 종료 코드 1, 설정 파일 문제는 2):
  models     /v1/models 에 llm.json 의 model 이 있는가
  auth       틀린 키는 401 로 막히는가(cloudflared 처럼 공개 주소일 때 특히 중요)
  tool       도구 호출 왕복: 모델이 도구를 부르고, 결과를 돌려주면 최종 답을 낸다
  json       response_format json_schema 로 한국어 구조화 출력
  think_off  생각 끔: reasoning 없이 답한다
  think_on   생각 켬: reasoning 이 content 와 따로 온다
참고(INFO, 종료 코드에 안 셈) mixed: 도구와 response_format 을 한 요청에 같이 주면 어떻게 되는가.

생각 켜고 끄기는 요청마다 extra_body={"chat_template_kwargs": {"enable_thinking": true|false}}.
llm.json 에 thinking.on / thinking.off 가 있으면 그것을 쓴다(llm.py 와 같은 형식).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import openai
from openai import OpenAI

DEFAULT_CONFIG = Path(__file__).resolve().with_name("llm.json")

TOOL_TEXT = "오늘 정말 고마웠어요"
TOOLS = [{
    "type": "function",
    "function": {
        "name": "count_syllables",
        "description": "한국어 문장의 한글 음절 수를 센다(공백·문장부호 제외).",
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "음절을 셀 한국어 문장"}},
            "required": ["text"],
        },
    },
}]

LINE_SCHEMA = {
    "type": "object",
    "properties": {
        "ko": {"type": "string"},
        "tone": {"type": "string", "enum": ["neutral", "happy", "sad", "angry", "surprised"]},
        "syllables": {"type": "integer"},
    },
    "required": ["ko", "tone", "syllables"],
    "additionalProperties": False,
}
# vLLM 의 구조화 출력은 모양만 강제하고 스키마 설명은 모델에 안 보인다. 규칙은 시스템 프롬프트에 쓴다.
LINE_SYSTEM = ("영어 대사를 한국어 더빙 대사로 옮긴다. JSON 으로만 답한다. "
               "ko: 자연스러운 한국어 대사, tone: neutral, happy, sad, angry, surprised 중 하나, "
               "syllables: ko 의 한글 음절 수(정수).")
LINE_EN = "I can't believe you actually came back for me!"

THINK_Q = "상자 3개에 사과가 17개씩, 다른 상자 2개에 23개씩 들어 있다. 사과는 모두 몇 개인가? 숫자만 답하라."
THINK_A = "97"


def count_syllables(text: str) -> int:
    return sum(1 for ch in text if "\uac00" <= ch <= "\ud7a3")


def has_hangul(text: str) -> bool:
    return count_syllables(text) > 0


def short(text: Any, n: int = 80) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= n else s[: n - 3] + "..."


def reasoning_of(msg: Any) -> str:
    """vLLM 은 생각 내용을 message.reasoning 에 준다(옛 이름 reasoning_content)."""
    for key in ("reasoning", "reasoning_content"):
        val = getattr(msg, key, None)
        if val is None:
            val = (getattr(msg, "model_extra", None) or {}).get(key)
        if val:
            return str(val)
    return ""


class CheckError(Exception):
    """점검 실패(설명을 그대로 보여 준다)."""


def load_config(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"[설정] {path} 이 없다. llm.json.example 을 복사해 Colab 이 출력한 값으로 채운다.")
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise SystemExit(f"[설정] {path} JSON 오류: {e}")
    if not isinstance(cfg, dict):
        raise SystemExit(f"[설정] {path} 는 JSON 객체여야 한다.")
    if cfg.get("backend", "openai") != "openai":
        raise SystemExit(f"[설정] backend 가 openai 가 아니다: {cfg.get('backend')!r}")
    for key in ("base_url", "api_key", "model"):
        val = cfg.get(key)
        if not isinstance(val, str) or not val.strip():
            raise SystemExit(f"[설정] {key} 가 비었다.")
        if val.strip().startswith("<"):
            raise SystemExit(f"[설정] {key} 가 아직 자리표시({val})다. Colab 이 출력한 값으로 바꾼다.")
    return cfg


def thinking_body(cfg: dict, on: bool) -> dict:
    body = (cfg.get("thinking") or {}).get("on" if on else "off")
    if isinstance(body, dict) and body:
        return body
    return {"chat_template_kwargs": {"enable_thinking": on}}


class Checker:
    def __init__(self, cfg: dict, timeout: float):
        self.cfg = cfg
        self.model = cfg["model"]
        self.timeout = timeout
        self.client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"],
                             timeout=timeout, max_retries=0)
        self.off = thinking_body(cfg, False)
        self.on = thinking_body(cfg, True)

    def chat(self, messages: list, extra_body: dict, **kw: Any):
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, extra_body=extra_body, **kw)
        return resp, time.perf_counter() - t0

    # ---- 점검들: 성공하면 설명 문자열, 실패하면 CheckError ----
    def check_models(self) -> str:
        models = self.client.models.list()
        ids = [m.id for m in models.data]
        if self.model not in ids:
            raise CheckError(f"model {self.model!r} 이 서버 목록에 없다: {ids}")
        extra = getattr(models.data[ids.index(self.model)], "max_model_len", None)
        return f"{self.model}" + (f" (max_model_len {extra})" if extra else "")

    def check_auth(self) -> str:
        bad = OpenAI(base_url=self.cfg["base_url"], api_key="wrong-key-for-check",
                     timeout=self.timeout, max_retries=0)
        try:
            bad.models.list()
        except openai.AuthenticationError:
            return "틀린 키는 401"
        raise CheckError("틀린 키로도 /v1/models 가 열린다(서버에 API 키가 안 걸림)")

    def check_tool(self) -> str:
        messages: list = [{"role": "user", "content":
                           f"다음 대사의 음절 수를 count_syllables 도구로 세고, 아라비아 숫자로 답해: {TOOL_TEXT}"}]
        resp, t1 = self.chat(messages, self.off, tools=TOOLS, tool_choice="auto", max_tokens=1024)
        msg = resp.choices[0].message
        calls = msg.tool_calls or []
        if not calls:
            raise CheckError(f"도구를 안 불렀다(finish={resp.choices[0].finish_reason}): {short(msg.content)}")
        messages.append({
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [{"id": c.id, "type": "function",
                            "function": {"name": c.function.name, "arguments": c.function.arguments}}
                           for c in calls],
        })
        expected = None
        for c in calls:
            if c.function.name != "count_syllables":
                raise CheckError(f"모르는 도구 이름: {c.function.name}")
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                raise CheckError(f"도구 인자가 JSON 이 아니다: {c.function.arguments!r}")
            text = str(args.get("text", ""))
            if not text:
                raise CheckError(f"도구 인자에 text 가 없다: {args}")
            expected = count_syllables(text)
            # tool_call_id 를 꼭 넣는다: gemma4 채팅 템플릿이 이 id 로 도구 이름을 찾는다
            messages.append({"role": "tool", "tool_call_id": c.id,
                             "content": json.dumps({"syllables": expected}, ensure_ascii=False)})
        resp2, t2 = self.chat(messages, self.off, tools=TOOLS, max_tokens=1024)
        msg2 = resp2.choices[0].message
        final = msg2.content or ""
        if msg2.tool_calls:
            raise CheckError(f"결과를 줬는데 또 도구를 불렀다: {[c.function.name for c in msg2.tool_calls]}")
        if not final.strip():
            raise CheckError(f"최종 답이 비었다(finish={resp2.choices[0].finish_reason})")
        if str(expected) not in final:
            raise CheckError(f"최종 답에 도구 결과 {expected} 가 없다: {short(final)}")
        return (f"도구 {len(calls)}개 호출 {t1:.2f}s + 최종 답 {t2:.2f}s, "
                f"인자 {short(calls[0].function.arguments, 40)}, 답: {short(final, 40)}")

    def check_json(self) -> str:
        resp, _ = self.chat(
            [{"role": "system", "content": LINE_SYSTEM}, {"role": "user", "content": LINE_EN}],
            self.off, max_tokens=1024,
            response_format={"type": "json_schema",
                             "json_schema": {"name": "dub_line", "schema": LINE_SCHEMA, "strict": True}})
        content = resp.choices[0].message.content or ""
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            raise CheckError(f"JSON 이 아니다(finish={resp.choices[0].finish_reason}): {short(content)}")
        if not isinstance(data, dict) or set(data) != {"ko", "tone", "syllables"}:
            raise CheckError(f"키가 스키마와 다르다: {short(content)}")
        if data["tone"] not in LINE_SCHEMA["properties"]["tone"]["enum"]:
            raise CheckError(f"tone 이 enum 밖이다: {data['tone']!r}")
        if not isinstance(data["syllables"], int) or not isinstance(data["ko"], str):
            raise CheckError(f"타입이 다르다: {short(content)}")
        if not has_hangul(data["ko"]):
            raise CheckError(f"ko 에 한글이 없다: {data['ko']!r}")
        real = count_syllables(data["ko"])
        return f"{data['ko']} / {data['tone']} / 음절 {data['syllables']}(실제 {real})"

    def _think(self, on: bool) -> str:
        resp, secs = self.chat([{"role": "user", "content": THINK_Q}],
                               self.on if on else self.off, max_tokens=4096 if on else 512)
        choice = resp.choices[0]
        content = choice.message.content or ""
        reasoning = reasoning_of(choice.message)
        usage = resp.usage.completion_tokens if resp.usage else "?"
        info = (f"{secs:.2f}s, 출력 토큰 {usage}, reasoning {len(reasoning)}자, "
                f"답 {short(content, 30)!r}{'' if THINK_A in content else ' (정답 97 아님)'}")
        if not content.strip():
            raise CheckError(f"답이 비었다(finish={choice.finish_reason}). {info}")
        if on and not reasoning:
            raise CheckError(f"생각을 켰는데 reasoning 이 없다(--reasoning-parser gemma4 확인). {info}")
        if not on and reasoning:
            raise CheckError(f"생각을 껐는데 reasoning 이 왔다. {info}")
        if not on and "<|channel>" in content:
            raise CheckError(f"생각 표시 토큰이 content 에 샜다. {info}")
        return info

    def check_think_off(self) -> str:
        return self._think(False)

    def check_think_on(self) -> str:
        return self._think(True)

    def info_mixed(self) -> str:
        resp, secs = self.chat(
            [{"role": "system", "content": LINE_SYSTEM + " 음절 수는 count_syllables 도구로 센다."},
             {"role": "user", "content": "Thank you so much."}],
            self.off, tools=TOOLS, tool_choice="auto", max_tokens=1024,
            response_format={"type": "json_schema",
                             "json_schema": {"name": "dub_line", "schema": LINE_SCHEMA, "strict": True}})
        msg = resp.choices[0].message
        if msg.tool_calls:
            return f"{secs:.2f}s 도구 {len(msg.tool_calls)}개 호출(JSON 강제는 다음 차례에)"
        return f"{secs:.2f}s 도구 호출 없이 content 만: {short(msg.content, 60)}"


def run(name: str, fn: Callable[[], str], info: bool = False) -> tuple[bool, BaseException | None]:
    t0 = time.perf_counter()
    err: BaseException | None = None
    try:
        detail, ok = fn(), True
    except CheckError as e:
        detail, ok = str(e), False
    except openai.APIStatusError as e:
        detail, ok, err = f"HTTP {e.status_code}: {short(e.message, 200)}", False, e
    except (openai.APIConnectionError, openai.APITimeoutError) as e:
        detail, ok, err = f"{type(e).__name__}: {short(str(e), 200)}", False, e
    except Exception as e:  # 점검 도구라 예상 못 한 오류도 FAIL 로 보여 준다
        detail, ok, err = f"{type(e).__name__}: {short(str(e), 200)}", False, e
    secs = time.perf_counter() - t0
    tag = "INFO" if info else ("PASS" if ok else "FAIL")
    print(f"[{tag}] {name:<10} {secs:6.2f}s  {detail}", flush=True)
    return ok, err


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(errors="replace")  # 콘솔 코드 페이지에 없는 글자로 죽지 않게
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(description="Colab vLLM(Gemma 4) 서버 점검")
    ap.add_argument("config", nargs="?", default=str(DEFAULT_CONFIG),
                    help="llm.json 경로(기본: 이 파일 옆 llm.json)")
    ap.add_argument("--timeout", type=float, default=None,
                    help="요청 하나의 제한 시간(초). 기본은 llm.json 의 timeout_s 또는 120")
    ap.add_argument("--skip-mixed", action="store_true", help="참고용 mixed 점검을 건너뛴다")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(Path(args.config))
    except SystemExit as e:
        print(e, file=sys.stderr)
        return 2
    timeout = args.timeout or float(cfg.get("timeout_s") or 120)
    print(f"서버 {cfg['base_url']}  모델 {cfg['model']}  제한 {timeout:.0f}s  openai {openai.__version__}")

    ck = Checker(cfg, timeout)
    ok, err = run("models", ck.check_models)
    if isinstance(err, (openai.APIConnectionError, openai.APITimeoutError)):
        print("서버에 닿지 않아 나머지를 건너뛴다. Colab 셀이 돌고 있는지, "
              "Tailscale 이 이 PC 에서 켜져 있는지(같은 tailnet), base_url 이 맞는지 확인.")
        return 1
    results = [ok]
    for name, fn in (("auth", ck.check_auth), ("tool", ck.check_tool), ("json", ck.check_json),
                     ("think_off", ck.check_think_off), ("think_on", ck.check_think_on)):
        results.append(run(name, fn)[0])
    if not args.skip_mixed:
        run("mixed", ck.info_mixed, info=True)

    failed = results.count(False)
    print(f"결과: {len(results) - failed}/{len(results)} PASS" + ("" if not failed else f", {failed} FAIL"))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
