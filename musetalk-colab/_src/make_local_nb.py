"""Colab 노트북(musetalk15_en_ko_compare_colab.ipynb)을 이 PC(윈도우)에서 도는 판으로 바꾼다.

python make_local_nb.py  →  ../musetalk15_en_ko_compare_local.ipynb

Colab 판과 같은 구간·자막·TTS 설정·MuseTalk 커밋을 쓰고, 바뀌는 것은 다음뿐이다.
- 경로: /content → D:\\musetalk (MuseTalk·가상환경), musetalk-colab\\work (입력·결과, .gitignore 의 work/)
- 설치 셀(3·4·5번) → 이미 깔린 환경을 확인하는 셀
- %%bash·!명령 → subprocess (윈도우 cmd 에는 env -u, cd && 가 없음)
- MuseTalk 은 scripts.inference 대신 로컬 사본 scripts.inference_safe (얼굴 없는 프레임·따옴표 없는 경로 결함 고친 것)
- ffmpeg drawtext 에 'D:' 콜론이 든 경로를 넣으면 옵션 구분자로 읽혀서, 글꼴·글자 파일을 작업 폴더에 두고 상대 경로로 쓴다
- 글꼴: 나눔고딕 대신 윈도우 맑은 고딕 굵게
- 마지막 셀: 드라이브 마운트 대신 결과 목록만 찍는다
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
SRC_NB = HERE.parent / "musetalk15_en_ko_compare_colab.ipynb"
OUT_NB = HERE.parent / "musetalk15_en_ko_compare_local.ipynb"

nb = json.loads(SRC_NB.read_text(encoding="utf-8"))
old = nb["cells"]


def src(i):
    s = old[i]["source"]
    return "".join(s) if isinstance(s, list) else s


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip("\n")}


def sub(s, a, b):
    assert s.count(a) == 1, f"바꿀 글이 정확히 한 번 있어야 함: {a!r} ({s.count(a)}번)"
    return s.replace(a, b)


# 원래 셀 번호가 바뀌면 여기서 바로 깨지게 제목으로 확인한다
EXPECT = {0: "# MuseTalk 1.5", 1: "## 1. GPU", 3: "## 2. 설정", 5: "## 3. MuseTalk 설치", 7: "## 4. TTS 설치",
          9: "## 5. MuseTalk 모델", 11: "## 6. 도구 파일", 12: "%%writefile /content/lipsync_tools.py",
          13: "%%writefile /content/make_tts.py", 14: "## 7. 영상 자르기", 16: "## 8. TTS", 18: "## 9. MuseTalk",
          20: "## 10. 비교", 22: "## 11. 미리", 24: "## 12. 내려받기", 26: "## 보는 법"}
for i, head in EXPECT.items():
    assert src(i).startswith(head), (i, src(i)[:40])

cells = []

# ------------------------------------------------------------------ 0. 소개
intro = src(0)
intro = sub(intro, "# MuseTalk 1.5 영어·한국어 립싱크 비교 (Colab)", "# MuseTalk 1.5 영어·한국어 립싱크 비교 (이 PC)")
intro = sub(intro, "로컬 `C:\\projects\\musetalk-colab\\MuseTalk`에 받아 둔 것과 같은 커밋입니다. "
                   "설치·모델 받기 셀은 `dubfit/notebooks/musetalk15_speed_colab.ipynb`와 같습니다.",
            "이 PC의 `D:\\musetalk\\MuseTalk`가 같은 커밋입니다.")
intro = sub(intro, "- **런타임**: L4 GPU 권장, T4도 됩니다. 처음 실행은 설치 포함 20~30분쯤으로 어림합니다(직접 재 본 값 아님).\n",
            "- **실행 환경**: 이 PC(윈도우, RTX 4070 12GB). Colab 판(`musetalk15_en_ko_compare_colab.ipynb`)에서 경로와 설치 셀만 바꿨습니다. "
            "바꾼 내용은 `_src/make_local_nb.py` 맨 위에 적혀 있습니다.\n")
intro = intro[:intro.index("### 실행 순서")] + r"""### 실행 순서

환경은 이미 깔려 있고 3~5번 셀은 확인만 합니다.

| 무엇 | 위치 |
|---|---|
| 원본 영상 | `D:\project\ko-sync-dub\musetalk-colab\ted.mp4` |
| MuseTalk (Python 3.10, torch 2.0.1 + CUDA 11.8) | `D:\musetalk\MuseTalk`, 가상환경 `.venv` |
| TTS (Python 3.11, chatterbox-tts 0.1.7, torch 2.6.0 + CUDA 12.4) | `D:\musetalk\tts_env` |
| 노트북 커널 (nbconvert, pandas) | `D:\musetalk\nb_env` |
| 입력·결과 | `musetalk-colab\work\in`, `work\out` (git 에는 안 올라감) |

- **한 번에 실행**: `musetalk-colab\run_local.cmd`. 실행된 노트북(출력 포함)은 `work\musetalk15_en_ko_compare_local_executed.ipynb`로 남습니다.
- **VS Code에서**: 커널로 `D:\musetalk\nb_env\Scripts\python.exe`를 고르고 모두 실행(Run All).
"""
cells.append(md(intro))

# ------------------------------------------------------------------ 1. GPU
cells.append(md(src(1)))
gpu = sub(src(2), 'print("주의: MuseTalk 쪽 torch 2.0.1(CUDA 11.8)이 이 GPU를 모를 수 있습니다. L4·T4·A100으로 바꾸세요.")',
          'print("주의: MuseTalk 쪽 torch 2.0.1(CUDA 11.8)이 이 GPU를 모를 수 있습니다.")')
cells.append(code(gpu))

# ------------------------------------------------------------------ 2. 설정
cells.append(md(src(3)))
settings = src(4)
a = settings.index('MT_COMMIT = "')
b = settings.index("LANGS =")
settings = settings[:a] + r'''MT_COMMIT = "c7513c27150a86d8c11222a5058940269fd06196"
BASE = "D:/project/ko-sync-dub/musetalk-colab"
SRC_VIDEO = f"{BASE}/ted.mp4"
MT = "D:/musetalk/MuseTalk"                       # 같은 커밋으로 받아 둔 MuseTalk
PY = f"{MT}/.venv/Scripts/python.exe"             # MuseTalk 가상환경 (Python 3.10)
TTS_PY = "D:/musetalk/tts_env/Scripts/python.exe"  # Chatterbox 가상환경 (Python 3.11)
RUN = f"{BASE}/work"                              # .gitignore 의 work/ 에 걸려 git 에 안 올라감
IN, OUT, WORK, TOOLS = f"{RUN}/in", f"{RUN}/out", f"{RUN}/tmp", f"{RUN}/tools"
for d in (IN, OUT, WORK, TOOLS):
    os.makedirs(d, exist_ok=True)

import subprocess
import sys
# 가상환경 명령에는 PYTHONPATH 를 빼고, 한글 출력이 cp949 로 깨지지 않게 UTF-8 을 건다.
# matplotlib 백엔드는 Colab 판과 같이 Agg (커널 쪽 값이 가상환경에 새지 않게).
VENV_ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
VENV_ENV.update(MPLBACKEND="Agg", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
PROGRESS = re.compile(r"\d+%\|")


def sh(cmd, cwd=None, log=None):
    """명령을 돌리며 출력을 그대로 찍는다. tqdm 진행 줄은 100%일 때만 남긴다. 종료 코드를 돌려준다."""
    p = subprocess.Popen(cmd, cwd=cwd, env=VENV_ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace")
    f = open(log, "w", encoding="utf-8") if log else None
    for line in p.stdout:
        if f:
            f.write(line)
        if PROGRESS.search(line) and "100%" not in line:
            continue
        print(line, end="", flush=True)
    rc = p.wait()
    if f:
        f.close()
    return rc


''' + settings[b:]
settings = sub(settings, "import os\n", "import os\nimport re\n")
cells.append(code(settings))

# ------------------------------------------------------------------ 3~5. 설치 → 확인
cells.append(md(r"""
## 3. MuseTalk 환경 확인

Colab 판은 여기서 설치합니다. 이 PC에는 `D:\musetalk\install_env.sh`로 같은 버전(Python 3.10, torch 2.0.1 + CUDA 11.8, mmcv 2.0.1, mmdet 3.1.0, mmpose 1.1.0 `--no-deps`, setuptools 70 미만)을 깔아 두었으므로 커밋과 import만 확인합니다.

MuseTalk은 원래 `scripts/inference.py` 대신 같은 폴더의 `scripts/inference_safe.py`로 돌립니다. 원래 스크립트에서 다음만 고친 사본입니다.
- 얼굴을 못 찾은 프레임이 있으면 그 뒤 입 모양이 한 칸씩 밀리고 영상이 끊기던 것 → 그 프레임은 원본 그대로 둠
- ffmpeg 명령의 경로에 따옴표가 없던 것
- 소리를 붙일 때 영상을 다시 압축하던 것 → 영상은 그대로 복사
"""))
cells.append(code(r'''
head = subprocess.run(["git", "-C", MT, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
print("MuseTalk 커밋:", head)
assert head == MT_COMMIT, "MuseTalk 커밋이 Colab 판과 다릅니다"
assert os.path.exists(f"{MT}/scripts/inference_safe.py"), "scripts/inference_safe.py 가 없습니다"
rc = sh([PY, "-c", "import torch, mmcv, mmpose\n"
         "from mmcv.ops import nms\n"
         "from mmpose.apis import inference_topdown, init_model\n"
         "print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '| mmcv', mmcv.__version__, "
         "'| mmpose', mmpose.__version__)"], cwd=MT)
assert rc == 0, "MuseTalk 가상환경 import 실패"
'''))

cells.append(md(r"""
## 4. TTS 환경 확인

Chatterbox는 torch 2.6.0을 요구해서 MuseTalk 환경과 섞을 수 없어 `D:\musetalk\tts_env`(Python 3.11)를 따로 둡니다. 깐 명령은 다음과 같습니다. PyPI의 윈도우용 torch는 CPU 판이라 CUDA 12.4 판을 같이 지정합니다.

```
uv venv -p 3.11 D:\musetalk\tts_env
uv pip install --python D:\musetalk\tts_env\Scripts\python.exe --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match chatterbox-tts==0.1.7 "torch==2.6.0+cu124" "torchaudio==2.6.0+cu124" "setuptools<81"
```

비교 영상 칸 이름에는 윈도우에 들어 있는 맑은 고딕 굵게(`C:\Windows\Fonts\malgunbd.ttf`)를 씁니다.
"""))
cells.append(code(r'''
rc = sh([TTS_PY, "-c", "import torch, perth\n"
         "from chatterbox.mtl_tts import ChatterboxMultilingualTTS, SUPPORTED_LANGUAGES\n"
         "assert perth.PerthImplicitWatermarker is not None, 'resemble-perth 를 못 불러옴 (pkg_resources 확인)'\n"
         "assert 'ko' in SUPPORTED_LANGUAGES and 'en' in SUPPORTED_LANGUAGES\n"
         "assert torch.cuda.is_available(), 'TTS 쪽 torch 가 CUDA 를 못 봄 (CPU 판 torch 가 깔렸는지 확인)'\n"
         "print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '| chatterbox OK, 한국어 지원')"])
assert rc == 0, "TTS 가상환경 import 실패"
# Chatterbox 토크나이저가 처음 만들어질 때 중국어 분절 모델(spacy_pkuseg)을 GitHub에서 받는다. 실패를 여기서 미리 본다.
assert sh([TTS_PY, "-c", "from spacy_pkuseg import pkuseg; pkuseg(); print('pkuseg 모델 준비됨')"]) == 0
FONT = "C:/Windows/Fonts/malgunbd.ttf"
print("글꼴:", FONT, os.path.exists(FONT))
'''))

cells.append(md(r"""
## 5. MuseTalk 모델 확인

v1.5 추론에 필요한 가중치가 `D:\musetalk\MuseTalk\models`에 받아져 있는지 봅니다(Colab 판 5번 셀이 받는 것과 같은 파일).
"""))
cells.append(code(r'''
NEED = ["models/musetalkV15/musetalk.json", "models/musetalkV15/unet.pth",
        "models/sd-vae/config.json", "models/sd-vae/diffusion_pytorch_model.bin",
        "models/whisper/config.json", "models/whisper/pytorch_model.bin", "models/whisper/preprocessor_config.json",
        "models/dwpose/dw-ll_ucoco_384.pth", "models/face-parse-bisent/79999_iter.pth",
        "models/face-parse-bisent/resnet18-5c106cde.pth"]
for p in NEED:
    full = f"{MT}/{p}"
    size = os.path.getsize(full) if os.path.exists(full) else 0
    print(f"{size / 1e6:9.1f}MB  {p}")
    assert size > 0, f"{p} 가 없습니다"
assert os.path.getsize(f"{MT}/models/face-parse-bisent/79999_iter.pth") == 53289463, "79999_iter.pth 크기가 다릅니다"
# 얼굴 찾기(S3FD) 가중치: Colab 판은 sfd 폴더에 받아 두고, 이 PC는 처음 실행 때 torch 허브 캐시에 받아 둠. 둘 중 하나면 된다.
SFD = [f"{MT}/musetalk/utils/face_detection/detection/sfd/s3fd.pth",
       os.path.expanduser("~/.cache/torch/hub/checkpoints/s3fd-619a316812.pth")]
sfd = next((p for p in SFD if os.path.exists(p) and os.path.getsize(p) > 0), None)
assert sfd, f"S3FD 가중치가 없습니다: {SFD}"
print(f"{os.path.getsize(sfd) / 1e6:9.1f}MB  {sfd}")
'''))

# ------------------------------------------------------------------ 6. 도구 파일
cells.append(md(src(11)))
tools = src(12)
tools = sub(tools, "%%writefile /content/lipsync_tools.py", "%%writefile D:/project/ko-sync-dub/musetalk-colab/work/tools/lipsync_tools.py")
tools = sub(tools, "TTS 가상환경(tts_env)과 Colab 기본 파이썬 양쪽에서 불러 쓴다.",
            "TTS 가상환경(tts_env)과 노트북 커널(nb_env) 양쪽에서 불러 쓴다.")
tools = sub(tools, "import os\nimport subprocess\n", "import os\nimport shutil\nimport subprocess\n")
# 윈도우: drawtext 의 fontfile=D:/... 는 콜론에서 옵션이 끊긴다. 작업 폴더에 두고 상대 경로로 쓰고 ffmpeg 을 거기서 돌린다.
tools = sub(tools, "    os.makedirs(tmp_dir, exist_ok=True)\n    s, cx, cy = crop\n",
            "    os.makedirs(tmp_dir, exist_ok=True)\n"
            "    # 윈도우: 필터 안의 'D:' 콜론이 옵션 구분자로 읽히므로 글꼴·글자 파일은 tmp_dir 기준 상대 경로로 쓴다\n"
            "    shutil.copy(font, os.path.join(tmp_dir, \"font\" + os.path.splitext(font)[1]))\n"
            "    font = \"font\" + os.path.splitext(font)[1]\n"
            "    s, cx, cy = crop\n")
tools = sub(tools, "        label_files.append(p)\n", "        label_files.append(os.path.basename(p))\n")
tools = sub(tools, "textfile={cap_file}:", "textfile={os.path.basename(cap_file)}:")
tools = sub(tools, "        subprocess.run(cmd, check=True)\n", "        subprocess.run(cmd, check=True, cwd=tmp_dir)\n")
cells.append(code(tools))
tts = sub(src(13), "%%writefile /content/make_tts.py", "%%writefile D:/project/ko-sync-dub/musetalk-colab/work/tools/make_tts.py")
cells.append(code(tts))

# ------------------------------------------------------------------ 7. 영상 자르기
cells.append(md(src(14)))
cut = src(15)
cut = sub(cut, 'sys.path.insert(0, "/content")', "sys.path.insert(0, TOOLS)")
a = cut.index("cands = [")
b = cut.index('print("원본 영상:", SRC)')
cut = cut[:a] + ('SRC = SRC_VIDEO\n'
                 'if not os.path.exists(SRC):\n'
                 '    raise FileNotFoundError(f"{SRC} 가 없습니다")\n') + cut[b:]
cells.append(code(cut))

# ------------------------------------------------------------------ 8. TTS
cells.append(md(src(16)))
tts_run = src(17)
tts_run = sub(tts_run, 'get_ipython().system(f"cd /content && {NOPP} MPLBACKEND=Agg {TTS_PY} /content/make_tts.py {WORK}/tts_job.json")',
              'rc = sh([TTS_PY, f"{TOOLS}/make_tts.py", f"{WORK}/tts_job.json"], cwd=TOOLS, log=f"{WORK}/tts.log")\n'
              'print("종료 코드", rc)')
cells.append(code(tts_run))

# ------------------------------------------------------------------ 9. MuseTalk
mt_md = sub(src(18), "원래 스크립트는 작업 중 오류가", "3번에서 말한 `inference_safe.py`로 돌립니다. 원래 스크립트는 작업 중 오류가")
cells.append(md(mt_md))
mt = src(19)
mt = sub(mt, 'sys.path.insert(0, "/content")', "sys.path.insert(0, TOOLS)")
mt = sub(mt, 'with open(f"{MT}/configs/inference/compare.yaml", "w") as f:',
         'with open(f"{MT}/configs/inference/compare.yaml", "w", encoding="utf-8") as f:')
a = mt.index("cmd = (f\"cd {MT}")
b = mt.index("t0 = time.time()")
mt = mt[:a] + ('cmd = [PY, "-m", "scripts.inference_safe", "--inference_config", "configs/inference/compare.yaml",\n'
               '       "--result_dir", "results/compare", "--unet_model_path", "models/musetalkV15/unet.pth",\n'
               '       "--unet_config", "models/musetalkV15/musetalk.json", "--version", "v15", "--batch_size", str(BATCH_SIZE),\n'
               '       "--saved_coord", "--use_saved_coord"] + (["--use_float16"] if USE_FP16 else [])\n') + mt[b:]
mt = sub(mt, "get_ipython().system(cmd)", 'rc = sh(cmd, cwd=MT, log=f"{WORK}/musetalk.log")\nprint("종료 코드", rc)')
cells.append(code(mt))

# ------------------------------------------------------------------ 10. 비교 영상
cells.append(md(src(20)))
cmp_ = src(21)
cmp_ = sub(cmp_, 'sys.path.insert(0, "/content")', "sys.path.insert(0, TOOLS)")
cmp_ = sub(cmp_, 'FONT = "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"', 'FONT = "C:/Windows/Fonts/malgunbd.ttf"')
cmp_ = sub(cmp_, 'glob.glob("/usr/share/fonts/truetype/**/*.ttf", recursive=True)', 'glob.glob("C:/Windows/Fonts/*.ttf")')
cells.append(code(cmp_))

# ------------------------------------------------------------------ 11. 미리 보기
cells.append(md(src(22)))
cells.append(code(sub(src(23), 'sys.path.insert(0, "/content")', "sys.path.insert(0, TOOLS)")))

# ------------------------------------------------------------------ 12. 결과
cells.append(md(r"""
## 12. 결과 파일

결과는 `musetalk-colab\work\out`에 있습니다. 이 PC에는 구글 드라이브 동기화 프로그램이 없어서 드라이브에는 따로 올립니다.
"""))
cells.append(code(r'''
for f in sorted(os.listdir(OUT)):
    print(f"{os.path.getsize(f'{OUT}/{f}') / 1e6:6.1f}MB  {f}")
print("\n결과 폴더:", OUT)
'''))

# ------------------------------------------------------------------ 보는 법·문제
tail = src(26)
tail = tail[:tail.index("## 문제가 생기면")] + r"""## 문제가 생기면

- **3번 import 오류**: `D:\musetalk\install_env.sh`로 MuseTalk 가상환경을 다시 만듭니다. setuptools가 70 이상으로 올라가 `pkg_resources`가 빠졌는지 먼저 봅니다.
- **4번 CUDA 못 봄**: TTS 가상환경에 CPU 판 torch가 들어간 것입니다. 4번 설명의 명령으로 cu124 판을 다시 넣습니다.
- **9번 얼굴 못 찾음 경고**: 장면 전환이나 무대 전경이 섞인 구간입니다. `inference_safe.py`는 그 프레임을 원본 그대로 두지만, 2번 설정에서 한 장면 안으로 구간을 옮기는 편이 낫습니다.
- **9번 결과 영상 없음**: `work\tmp\musetalk.log`에서 `Error occurred during processing` 앞쪽을 봅니다. GPU를 다른 프로그램(로컬 LLM 등)이 잡고 있으면 메모리가 모자랄 수 있습니다.
- **8번 표의 빠르기가 1.5배 이상**: 번역문이 길어 말이 너무 빨라진 것입니다. 2번 설정의 `ko` 문장을 줄이면 됩니다.
"""
cells.append(md(tail))

out = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
for i, c in enumerate(out["cells"]):
    c["id"] = f"cell-{i:02d}"
OUT_NB.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
assert not re.search(r"/content|NOPP|get_ipython", "".join(c["source"] for c in cells if c["cell_type"] == "code")), \
    "코드 셀에 Colab 전용 글이 남음"
print("저장:", OUT_NB, len(cells), "칸")
