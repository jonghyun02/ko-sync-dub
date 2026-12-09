"""윈도 직접 실행 설치(1_install_dubapp.cmd)와 맞물리는 설정 시험: LatentSync 위치·점검, PATH 덧붙이기, 실행 도구의 저장소 경로.
GPU·네트워크 없이 돈다. windows-local 폴더에서 dubpipe 가상환경 파이썬으로:

    ..\\dubpipe\\.venv\\Scripts\\python.exe -X utf8 scripts\\test_windows_setup.py
"""

from __future__ import annotations

import ast
import importlib
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent   # windows-local/scripts
WIN = HERE.parent                        # windows-local
REPO = WIN.parent
APP = REPO / "dubapp"
sys.path.insert(0, str(APP))
TMP = Path(tempfile.mkdtemp(prefix="dubapp_setup_"))


def load_config(**env: str | None):
    """환경변수를 바꿔 config 를 다시 읽는다(끝나면 환경변수는 원래대로)."""
    saved = dict(os.environ)
    try:
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        import config

        return importlib.reload(config)
    finally:
        os.environ.clear()
        os.environ.update(saved)


def test_latentsync_dir_default() -> None:
    cfg = load_config(DUBAPP_LATENTSYNC_DIR=None, DUBAPP_LATENTSYNC_PY=None)
    assert cfg.LATENTSYNC_DIR == REPO / "third_party" / "LatentSync", cfg.LATENTSYNC_DIR
    assert cfg.LATENTSYNC_PY == cfg.LATENTSYNC_DIR / ".venv" / "Scripts" / "python.exe"
    assert cfg.LATENTSYNC_RUNNER == APP / "lipsync" / "run_long.py" and cfg.LATENTSYNC_RUNNER.is_file()
    assert cfg.LATENTSYNC_PREP.is_file() and cfg.LATENTSYNC_RUNNER_CACHED.is_file()


def test_latentsync_dir_env_relative_and_absolute() -> None:
    cfg = load_config(DUBAPP_LATENTSYNC_DIR=os.path.join("x", "LS"))
    assert cfg.LATENTSYNC_DIR == (REPO / "x" / "LS").resolve(), cfg.LATENTSYNC_DIR
    absolute = str(TMP / "한글 폴더" / "LatentSync")
    cfg = load_config(DUBAPP_LATENTSYNC_DIR=absolute)
    assert cfg.LATENTSYNC_DIR == Path(absolute)


def test_latentsync_dir_exported_for_children() -> None:
    saved = os.environ.get("LATENTSYNC_DIR")
    try:
        os.environ["DUBAPP_LATENTSYNC_DIR"] = str(TMP / "ls_export")
        import config

        importlib.reload(config)
        assert os.environ["LATENTSYNC_DIR"] == str(TMP / "ls_export")  # worker.BASE_ENV 가 이것을 물려받는다
    finally:
        os.environ.pop("DUBAPP_LATENTSYNC_DIR", None)
        if saved is None:
            os.environ.pop("LATENTSYNC_DIR", None)
        else:
            os.environ["LATENTSYNC_DIR"] = saved


def test_latentsync_missing() -> None:
    ls = TMP / "ls_missing"
    files = [ls / ".venv" / "Scripts" / "python.exe", ls / "checkpoints_v15" / "latentsync_unet.pt",
             ls / "checkpoints" / "whisper" / "tiny.pt"]
    for f in files:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
    (ls / "latentsync").mkdir()
    cfg = load_config(DUBAPP_LATENTSYNC_DIR=str(ls), DUBAPP_LATENTSYNC_PY=None)
    assert cfg.latentsync_missing() == [], cfg.latentsync_missing()
    files[1].unlink()
    lack = cfg.latentsync_missing()
    assert len(lack) == 1 and "latentsync_unet.pt" in lack[0], lack


def test_extend_path_appends_once_and_keeps_order() -> None:
    import config

    ff, venv = TMP / "ff" / "bin", TMP / "dp"
    (venv / ".venv" / "Scripts").mkdir(parents=True)
    ff.mkdir(parents=True)
    saved = (os.environ.get("PATH", ""), config.FFMPEG_DIR, config.DUBPIPE_DIR)
    try:
        config.FFMPEG_DIR, config.DUBPIPE_DIR = ff, venv
        os.environ["PATH"] = os.pathsep.join([r"C:\first", r"C:\second"])
        config._extend_path()
        config._extend_path()
        parts = os.environ["PATH"].split(os.pathsep)
        assert parts[:2] == [r"C:\first", r"C:\second"], parts  # 이미 깔린 프로그램이 먼저
        assert parts.count(str(ff)) == 1 and parts.count(str(venv / ".venv" / "Scripts")) == 1, parts
    finally:
        os.environ["PATH"], config.FFMPEG_DIR, config.DUBPIPE_DIR = saved


def test_ytdlp_choice() -> None:
    cfg = load_config(DUBAPP_YTDLP=r"D:\tools\yt-dlp.exe")
    assert cfg.YTDLP_CMD == [r"D:\tools\yt-dlp.exe"]
    cfg = load_config(DUBAPP_YTDLP=None)
    venv = REPO / "dubpipe" / ".venv"
    if (venv / "Lib" / "site-packages" / "yt_dlp").is_dir():
        # 실행기 exe 가 아니라 python -m 으로(저장소를 옮겨도 됨)
        assert cfg.YTDLP_CMD == [str(venv / "Scripts" / "python.exe"), "-m", "yt_dlp"], cfg.YTDLP_CMD
    else:
        assert cfg.YTDLP_CMD == ["yt-dlp"], cfg.YTDLP_CMD


def test_latentsync_py_relative_to_repo() -> None:
    cfg = load_config(DUBAPP_LATENTSYNC_DIR=None, DUBAPP_LATENTSYNC_PY=os.path.join("x", "py.exe"))
    assert cfg.LATENTSYNC_PY == (REPO / "x" / "py.exe").resolve(), cfg.LATENTSYNC_PY


def test_setup_files_format() -> None:
    """윈도 PowerShell 5.1 과 cmd 가 읽는 형식: setup.ps1 은 UTF-8 BOM 하나·CRLF, .cmd·고정 목록은 ASCII·CRLF."""
    ps1 = (HERE / "setup.ps1").read_bytes()
    bom = b"\xef\xbb\xbf"
    assert ps1.startswith(bom) and not ps1[3:].startswith(bom), "setup.ps1 BOM"
    crlf_files = [WIN / "1_install_dubapp.cmd", WIN / "2_run_dub_server.cmd", WIN / "run_chat_dev_server_no_gpu.cmd",
                  WIN / "allow_tailscale_firewall.cmd", WIN / "local.cmd.example", HERE / "tailscale_firewall.ps1"]
    ascii_files = [*crlf_files, HERE / "constraints-dubpipe.txt", HERE / "constraints-torch.txt",
                   HERE / "requirements-latentsync.txt"]
    for f in [HERE / "setup.ps1", *crlf_files]:
        b = f.read_bytes()
        assert b.count(b"\n") == b.count(b"\r\n"), f"{f.name} 는 CRLF 여야 함"
    for f in ascii_files:
        f.read_bytes().decode("ascii")  # 한글이 섞이면 cmd·pip 가 코드페이지로 잘못 읽는다


def test_setup_version_matches() -> None:
    import re

    ps = re.search(r"^\$SetupVersion = (\d+)", (HERE / "setup.ps1").read_text(encoding="utf-8-sig"), re.M)
    cmd = re.search(r'^set "SETUP_VER=(\d+)"', (WIN / "2_run_dub_server.cmd").read_text(encoding="ascii"), re.M)
    assert ps and cmd and ps.group(1) == cmd.group(1), (ps and ps.group(1), cmd and cmd.group(1))


def test_setup_ps1_parses() -> None:
    import subprocess

    if os.name != "nt" or not shutil.which("powershell"):
        return
    script = ("$e=$null; [void][System.Management.Automation.Language.Parser]::ParseFile("
              f"'{HERE / 'setup.ps1'}',[ref]$null,[ref]$e); $e.Count")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == "0", out.stdout + out.stderr


def _runner_repo(path: Path, env: dict[str, str]) -> str:
    """실행 도구의 `REPO = ...` 식만 떼어 계산한다(torch 등을 불러오지 않고)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "REPO")
    saved = dict(os.environ)
    try:
        os.environ.clear()
        os.environ.update(env)
        return eval(compile(ast.Expression(node.value), str(path), "eval"), {"os": os, "__file__": str(path)})
    finally:
        os.environ.clear()
        os.environ.update(saved)


def test_runner_repo_paths() -> None:
    for name in ("run_long.py", "prep_faces.py", "run_long_facecache.py"):
        path = APP / "lipsync" / name
        assert _runner_repo(path, {}) == str(REPO / "third_party" / "LatentSync"), name
        assert _runner_repo(path, {"LATENTSYNC_DIR": r"E:\ls"}) == r"E:\ls", name


def main() -> int:
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}", flush=True)
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}", flush=True)
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} 통과", flush=True)
    shutil.rmtree(TMP, ignore_errors=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
