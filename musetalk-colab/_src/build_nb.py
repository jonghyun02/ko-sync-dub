"""musetalk15_en_ko_compare_colab.ipynb 를 만든다. 자막 문장은 SRT 에서 직접 읽어 넣는다."""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
OUT_NB = Path(sys.argv[1])
EN_SRT = Path(r"C:\Users\jongh\Desktop\[English] Grit The Power of Passion and Perseverance  Angela Lee Duckworth  TED [DownSub.com].srt")
KO_SRT = Path(r"C:\Users\jongh\Desktop\TED\번역 오류율 비교 (2026-12-03)\Sonnet 번역 2회.srt")


def read_srt(p):
    cues = []
    for block in p.read_text(encoding="utf-8-sig").strip().split("\n\n"):
        lines = block.strip().split("\n")
        m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+) --> (\d+):(\d+):(\d+)[,.](\d+)", lines[1])
        g = list(map(int, m.groups()))
        cues.append({"n": int(lines[0]),
                     "start": g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000,
                     "end": g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000,
                     "text": " ".join(lines[2:]).strip()})
    return cues


en, ko = read_srt(EN_SRT), read_srt(KO_SRT)
assert len(en) == len(ko)
for a, b in zip(en, ko):
    assert abs(a["start"] - b["start"]) < 1e-6 and abs(a["end"] - b["end"]) < 1e-6, (a, b)

SEG_DEF = {
    "front": ("정면", 193.40, 207.80, range(58, 62)),
    "side": ("측면", 277.50, 292.30, range(90, 94)),
}
segments = {}
for key, (name, s, e, nums) in SEG_DEF.items():
    cues = []
    for n in nums:
        a, b = en[n - 1], ko[n - 1]
        assert a["n"] == n and s <= a["start"] and a["end"] <= e, (n, a)
        cues.append({"start": a["start"], "end": a["end"], "en": a["text"], "ko": b["text"]})
    segments[key] = {"name": name, "start": s, "end": e, "cues": cues}


def seg_code():
    out = ["SEGMENTS = {"]
    notes = {"front": "정면 위주. 196~200초에 잠깐 고개를 옆으로 돌림. 장면 193.4초 이전·207.9초에서 바뀜",
             "side": "고개를 돌린 3/4 옆얼굴 위주. 장면 277.1~296.9초"}
    for key, seg in segments.items():
        out.append(f'    "{key}": {{  # {notes[key]}')
        out.append(f'        "name": "{seg["name"]}", "start": {seg["start"]:.2f}, "end": {seg["end"]:.2f},')
        out.append('        "cues": [')
        for c in seg["cues"]:
            out.append(f'            {{"start": {c["start"]:.2f}, "end": {c["end"]:.2f},')
            out.append(f'             "en": {json.dumps(c["en"], ensure_ascii=False)},')
            out.append(f'             "ko": {json.dumps(c["ko"], ensure_ascii=False)}}},')
        out.append("        ],")
        out.append("    },")
    out.append("}")
    return "\n".join(out)


cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                  "source": s.strip("\n")})


# ------------------------------------------------------------------ 0. 소개
md(r"""
# MuseTalk 1.5 영어·한국어 립싱크 비교 (Colab)

TED 강연(`ted.mp4`, Angela Lee Duckworth "Grit") 두 구간을 MuseTalk 1.5로 입만 다시 그려서, **영어 소리일 때와 한국어 소리일 때 입 모양 품질**을 나란히 봅니다.

| 구간 | 시간 (ted.mp4 기준) | 얼굴 방향 |
|---|---|---|
| 정면 | 193.4~207.8초 (14.4초, 자막 58~61번) | 정면 위주. 196~200초에 잠깐 고개를 돌림 |
| 측면 | 277.5~292.3초 (14.8초, 자막 90~93번) | 고개를 돌린 3/4 옆얼굴 위주 |

두 구간 모두 한 장면 안이고, 말이 끊기는 곳에서 자릅니다. 장면이 바뀌거나 얼굴이 작은 무대 전경이 섞이면 MuseTalk이 얼굴을 놓쳐 결과가 끊깁니다.

**비교 영상 칸** (얼굴 부분을 잘라 키운 화면)

1. **원본**: 실제 입
2. **MuseTalk · 영어 원음**: 원래 강연 소리로 입을 다시 그림
3. **MuseTalk · 영어 TTS**: 영어 자막을 TTS로 읽혀 다시 그림 (`ADD_EN_TTS = False`면 빠짐)
4. **MuseTalk · 한국어 TTS**: 한국어 번역을 TTS로 읽혀 다시 그림

영상은 같은 화면을 소리만 바꿔 2~3번 틀어 줍니다. 아래 노란 글씨가 지금 나오는 소리이고, 그 소리로 만든 칸에 노란 테두리가 쳐집니다.

- **영어 원음만으로도 비교가 되나?** 됩니다. MuseTalk은 소리만 보고 입을 새로 그리므로 2번 칸도 생성 결과입니다. 다만 2번은 사람 목소리, 4번은 TTS에 길이까지 맞춘 소리라서 차이가 언어 때문인지 TTS 때문인지 갈리지 않습니다. 그래서 3번(영어 TTS) 칸을 같이 둡니다. 3번과 4번은 TTS 설정(목소리, cfg 0, 시드)이 같아서 **3번 ↔ 4번이 언어 차이를 보는 비교**이고, 2번 ↔ 3번은 TTS 때문에 생기는 차이입니다. 단, 한국어 문장이 더 길어 자리에 맞추느라 더 빠르게 한 문장이 있을 수 있습니다(8번 표의 빠르기).
- **자막**: 영어는 `[English] Grit … [DownSub.com].srt`, 한국어는 옆 세션의 `Sonnet 번역 2회.srt`(싱크 오류 0, 빈 큐 0)입니다. 문장은 2번 셀에 들어 있어 따로 올릴 필요가 없습니다.
- **TTS**: [Chatterbox Multilingual](https://github.com/resemble-ai/chatterbox) (Resemble AI, MIT 라이선스, 한국어 포함 23개 언어). 강연자 원음 10초로 목소리를 맞춥니다. 자막 큐마다 만들어 큐 시작 시각에 놓고, 다음 큐 전까지 안 들어가면 그만큼 빠르게 합니다(8번 셀 표에 배수가 나옴).
- **MuseTalk**: 2026-11-30 커밋 `c7513c2`로 고정합니다. 로컬 `C:\projects\musetalk-colab\MuseTalk`에 받아 둔 것과 같은 커밋입니다. 설치·모델 받기 셀은 `dubfit/notebooks/musetalk15_speed_colab.ipynb`와 같습니다.
- **런타임**: L4 GPU 권장, T4도 됩니다. 처음 실행은 설치 포함 20~30분쯤으로 어림합니다(직접 재 본 값 아님).
- 결과에는 AI 생성 영상·음성이 들어 있습니다. 비교 연구용으로만 쓰고 밖에 올리지 마세요.

### 실행 순서

1. **`ted.mp4`를 `/content`에 올립니다.**
   - VS Code: 탐색기에서 `ted.mp4` 오른쪽 클릭 → **Upload to Colab**
   - Colab 웹: 왼쪽 **파일** 패널에 끌어다 놓기
2. (VS Code) 결과를 받으려면 명령 팔레트 → **Colab: Mount Google Drive to Server...** 로 드라이브를 연결해 둡니다. 연결돼 있으면 마지막 셀이 `내 드라이브/립싱크 비교 (2026-12-03)`에 복사합니다.
3. **모두 실행(Run All)**.
""")

# ------------------------------------------------------------------ 1. GPU
md("## 1. GPU 확인")
code(r'''
import subprocess

gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
                     capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
name, mem_mib, cc = [s.strip() for s in gpu.split(",")]
print(f"{name} / VRAM {int(mem_mib) / 1024:.1f}GB / compute capability {cc}")
if float(cc) > 9.0:
    print("주의: MuseTalk 쪽 torch 2.0.1(CUDA 11.8)이 이 GPU를 모를 수 있습니다. L4·T4·A100으로 바꾸세요.")
''')

# ------------------------------------------------------------------ 2. 설정
md(r"""
## 2. 설정

구간을 바꾸려면 `start`·`end`와 그 안에 드는 자막 큐(`cues`)를 같이 바꿉니다. 큐 시각은 ted.mp4 기준 초입니다.
""")
code(r'''
import os

# 자막: 영어 = [English] Grit ... [DownSub.com].srt, 한국어 = 옆 세션 'Sonnet 번역 2회.srt'
''' + seg_code() + r'''

ADD_EN_TTS = True            # 영어도 TTS로 만들어 한 칸 더 둔다 (한국어와 같은 조건의 영어 기준선)
VOICE_CLONE = True           # 강연자 원음으로 TTS 목소리를 맞춘다. False면 Chatterbox 기본 목소리
VOICE_REF = (45.0, 55.0)     # 목소리 참고로 쓸 원음 구간(초). 강연 중 말이 끊기지 않는 10초
TTS_CFG = {"en": 0.0, "ko": 0.0}  # 한국어는 0: 참고 음성(영어) 억양이 옮지 않게 하라는 Chatterbox README 권장값.
                                  # 영어도 0으로 맞춰 3번·4번 칸이 언어만 다르게 한다
TTS_MAX_TRY = 4              # 문장이 잘려 짧게 나오면 시드를 바꿔 다시 만드는 횟수
TTS_EXAGGERATION = 0.5       # Chatterbox 기본값
TTS_TEMPERATURE = 0.8        # Chatterbox 기본값
TTS_SEED = 1234
USE_FP16 = True              # MuseTalk 원래 스크립트의 --use_float16
BATCH_SIZE = 8               # MuseTalk 원래 스크립트 기본값

MT_COMMIT = "c7513c27150a86d8c11222a5058940269fd06196"
MT = "/content/MuseTalk"
PY = "/content/mt_env/bin/python"
TTS_PY = "/content/tts_env/bin/python"
IN, OUT, WORK = "/content/in", "/content/out", "/content/work"
for d in (IN, OUT, WORK):
    os.makedirs(d, exist_ok=True)
os.environ["MT_COMMIT"] = MT_COMMIT
# Colab 커널은 MPLBACKEND를 자기 전용 값(matplotlib_inline)으로 걸어 두고, %%bash·! 로 띄운 프로세스도 이 값을 물려받는다.
# 따로 만든 가상환경에는 그 모듈이 없어서 matplotlib import가 ValueError로 죽으므로 Agg로 바꾼다.
os.environ["MPLBACKEND"] = "Agg"
# Colab 이 PYTHONPATH 를 걸어 둘 때가 있다. 따로 만든 가상환경에 Colab 쪽 패키지가 섞이지 않게 가상환경 명령 앞에 붙인다.
NOPP = "env -u PYTHONPATH"
VENV_ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

LANGS =["ko", "en"] if ADD_EN_TTS else ["ko"]
AUDIOS = [("en_orig", "영어 원음")] + ([("en_tts", "영어 TTS")] if ADD_EN_TTS else []) + [("ko_tts", "한국어 TTS")]
for key, seg in SEGMENTS.items():
    print(f"{seg['name']}: {seg['start']}~{seg['end']}초 ({seg['end'] - seg['start']:.1f}초), 자막 {len(seg['cues'])}개")
print("MuseTalk 실행:", " / ".join(label for _, label in AUDIOS))
''')

# ------------------------------------------------------------------ 3. MuseTalk 설치
md(r"""
## 3. MuseTalk 설치 (처음 한 번)

`musetalk15_speed_colab.ipynb`와 같은 방법입니다. README 버전(Python 3.10, torch 2.0.1 + CUDA 11.8, mmcv 2.0.1, mmdet 3.1.0, mmpose 1.1.0)을 따로 만든 가상환경 `/content/mt_env`에 넣습니다. Colab 기본 파이썬에는 mmcv 2.0.1 빌드 파일이 없기 때문입니다.

- tensorflow·tensorboard·gradio는 학습과 웹 데모(`app.py`)에서만 써서 뺍니다.
- mmpose 1.1.0은 의존성에 chumpy가 있는데 chumpy는 빌드가 깨집니다. mmpose 코드가 chumpy를 import하지 않으므로 `--no-deps`로 넣습니다.
- **setuptools는 81 미만으로 고정합니다.** `from mmpose.apis import ...`가 불러오는 순간 mmengine이 `pkg_resources`를 찾는데, setuptools는 82부터 `pkg_resources`를 뺐습니다. 고정하지 않으면 xtcocotools를 따라 최신판(84.x)이 들어와 `No module named 'pkg_resources'`로 죽습니다. `musetalk15_speed_colab.ipynb`에는 이 고정이 없습니다.
""")
code(r'''
%%bash
set -e
: "${MT_COMMIT:?2번 설정 셀을 먼저 실행하세요}"
export MPLBACKEND=Agg
unset PYTHONPATH
cd /content
[ -d MuseTalk ] || git clone -q https://github.com/TMElyralab/MuseTalk.git
cd MuseTalk
git checkout -q "$MT_COMMIT"
pip -q install uv
[ -x /content/mt_env/bin/python ] || uv venv -q -p 3.10 /content/mt_env
PY=/content/mt_env/bin/python

grep -v -i -E '^(tensorflow|tensorboard|gradio)' requirements.txt > /tmp/mt_req.txt
echo 'numpy==1.23.5' > /tmp/mt_cons.txt   # README 버전으로 묶어 mm 패키지들이 끌어올리지 못하게 막는다
echo 'setuptools<81' >> /tmp/mt_cons.txt  # 82부터 pkg_resources 가 빠짐. mmengine 이 mmpose.apis import 때 쓴다
uv pip install -q --python $PY \
  --extra-index-url https://download.pytorch.org/whl/cu118 --index-strategy unsafe-best-match \
  -c /tmp/mt_cons.txt -r /tmp/mt_req.txt \
  torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 "setuptools<81" \
  mmengine==0.10.7 mmdet==3.1.0 json_tricks munkres xtcocotools \
  "mmcv @ https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.0/mmcv-2.0.1-cp310-cp310-manylinux1_x86_64.whl"
uv pip install -q --python $PY --no-deps mmpose==1.1.0

$PY -c "
import torch, mmcv, mmpose
from mmcv.ops import nms
from mmpose.apis import inference_topdown, init_model
print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '| mmcv', mmcv.__version__, '| mmpose', mmpose.__version__)
"
''')

# ------------------------------------------------------------------ 4. TTS 설치
md(r"""
## 4. TTS 설치 (처음 한 번)

Chatterbox는 torch 2.6.0, transformers 5.2.0을 요구해서 MuseTalk 환경과 섞을 수 없습니다. Python 3.11 가상환경 `/content/tts_env`를 따로 만듭니다.
Chatterbox가 쓰는 워터마크 라이브러리(resemble-perth)도 `pkg_resources`를 찾으므로 setuptools를 81 미만으로 같이 넣습니다. 빠지면 모델을 만들 때 `'NoneType' object is not callable`로 죽습니다.
비교 영상 칸 이름에 쓸 한글 글꼴(나눔고딕)도 여기서 설치합니다.
""")
code(r'''
%%bash
set -e
export MPLBACKEND=Agg
unset PYTHONPATH
pip -q install uv
[ -x /content/tts_env/bin/python ] || uv venv -q -p 3.11 /content/tts_env
uv pip install -q --python /content/tts_env/bin/python chatterbox-tts==0.1.7 "setuptools<81"
/content/tts_env/bin/python -c "
import torch, perth
from chatterbox.mtl_tts import ChatterboxMultilingualTTS, SUPPORTED_LANGUAGES
assert perth.PerthImplicitWatermarker is not None, 'resemble-perth 를 못 불러옴 (pkg_resources 확인)'
assert 'ko' in SUPPORTED_LANGUAGES and 'en' in SUPPORTED_LANGUAGES
print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '| chatterbox OK, 한국어 지원')
"
# Chatterbox 토크나이저가 처음 만들어질 때 중국어 분절 모델(spacy_pkuseg)을 GitHub에서 받는다. 실패를 여기서 미리 본다.
/content/tts_env/bin/python -c "from spacy_pkuseg import pkuseg; pkuseg()" > /dev/null
echo "pkuseg 모델 준비됨"
(apt-get -qq update && apt-get -qq install -y fonts-nanum) > /dev/null 2>&1 || echo "나눔 글꼴 설치 실패: 칸 이름을 영어로 씁니다"
ls /usr/share/fonts/truetype/nanum/NanumGothicBold.ttf 2>/dev/null || true
''')

# ------------------------------------------------------------------ 5. 모델 받기
md(r"""
## 5. MuseTalk 모델 받기

v1.5 추론에 필요한 것만 받습니다. 얼굴 분할 가중치(`79999_iter.pth`)는 원래 구글 드라이브라 막힐 때가 있어서, 크기(53,289,463바이트)가 안 맞으면 Hugging Face 사본에서 받습니다.
Chatterbox 가중치는 7번 셀에서 처음 불러올 때 받습니다.
""")
code(r'''
%%bash
set -e
cd /content/MuseTalk
HF=/content/mt_env/bin/huggingface-cli
$HF download TMElyralab/MuseTalk musetalkV15/musetalk.json musetalkV15/unet.pth --local-dir models
$HF download stabilityai/sd-vae-ft-mse config.json diffusion_pytorch_model.bin --local-dir models/sd-vae
$HF download openai/whisper-tiny config.json pytorch_model.bin preprocessor_config.json --local-dir models/whisper
$HF download yzd-v/DWPose dw-ll_ucoco_384.pth --local-dir models/dwpose

mkdir -p models/face-parse-bisent
FP=models/face-parse-bisent/79999_iter.pth
size() { stat -c %s "$1" 2>/dev/null || echo 0; }
[ "$(size $FP)" = 53289463 ] || /content/mt_env/bin/gdown -q 154JgKpzCPW82qINcVieuPH3fZ2e0P812 -O $FP || true
[ "$(size $FP)" = 53289463 ] || curl -fsSL -o $FP https://huggingface.co/ManyOtherFunctions/face-parse-bisent/resolve/main/79999_iter.pth
[ "$(size $FP)" = 53289463 ] || { echo "79999_iter.pth 받기 실패"; exit 1; }
[ -s models/face-parse-bisent/resnet18-5c106cde.pth ] || \
  curl -fsSL -o models/face-parse-bisent/resnet18-5c106cde.pth https://download.pytorch.org/models/resnet18-5c106cde.pth

SFD=musetalk/utils/face_detection/detection/sfd/s3fd.pth
[ -s $SFD ] || curl -fsSL -o $SFD https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth
du -sh models/* $SFD
''')

# ------------------------------------------------------------------ 6. 도구 파일
md(r"""
## 6. 도구 파일 쓰기

- `lipsync_tools.py`: 음성 길이 맞추기, 얼굴 자르기 상자, 비교 영상 합치기. numpy와 ffmpeg만 씁니다.
- `make_tts.py`: TTS 가상환경에서 돌아가는 음성 생성 스크립트.
""")
code("%%writefile /content/lipsync_tools.py\n" + (HERE / "lipsync_tools.py").read_text(encoding="utf-8"))
code("%%writefile /content/make_tts.py\n" + (HERE / "make_tts.py").read_text(encoding="utf-8"))

# ------------------------------------------------------------------ 7. 영상 준비
md(r"""
## 7. 영상 자르기 (25fps)

MuseTalk은 25fps 영상으로 학습됐고, 원래 스크립트는 영상 fps를 그대로 쓰므로 ted.mp4(30fps)를 25fps로 바꿔 자릅니다.
영어 원음, 목소리 참고용 원음 10초도 같이 뽑습니다. 아래 그림에서 구간마다 얼굴이 계속 크게 나오는지 확인하세요.
""")
code(r'''
import glob
import shutil
import subprocess
import sys

import numpy as np
from IPython.display import Image, display
from PIL import Image as PILImage

sys.path.insert(0, "/content")
import importlib
import lipsync_tools as lt
importlib.reload(lt)

cands = ["/content/ted.mp4", "/content/ted_원본.mp4"] + sorted(glob.glob("/content/*.mp4"))
SRC = next((p for p in cands if os.path.exists(p)), None)
if SRC is None:
    raise FileNotFoundError("ted.mp4 가 /content 에 없습니다. 맨 위 '실행 순서' 1번대로 올린 뒤 이 셀부터 다시 실행하세요. "
                            f"지금 /content: {sorted(os.listdir('/content'))}")
print("원본 영상:", SRC)

def ff(*args):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *map(str, args)], check=True)

for key, seg in SEGMENTS.items():
    dur = seg["end"] - seg["start"]
    ff("-ss", f"{seg['start']:.3f}", "-i", SRC, "-t", f"{dur:.3f}", "-r", "25",
       "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", f"{IN}/{key}.mp4")
    ff("-ss", f"{seg['start']:.3f}", "-i", SRC, "-t", f"{dur:.3f}", "-vn", "-ac", "1", "-ar", "44100",
       "-c:a", "pcm_s16le", f"{IN}/{key}_en_orig.wav")
    n = lt.count_frames(f"{IN}/{key}.mp4")
    print(f"{seg['name']}: {n}프레임 = {n / 25:.2f}초")

    tiles = []
    for t in np.linspace(0.2, dur - 0.3, 6):
        ff("-ss", f"{t:.2f}", "-i", f"{IN}/{key}.mp4", "-frames:v", "1", "-vf", "scale=240:-2", f"{WORK}/_thumb.png")
        tiles.append(PILImage.open(f"{WORK}/_thumb.png").copy())
    strip = PILImage.new("RGB", (sum(t.width for t in tiles), tiles[0].height))
    x = 0
    for t in tiles:
        strip.paste(t, (x, 0))
        x += t.width
    strip.save(f"{WORK}/{key}_strip.png")
    display(Image(f"{WORK}/{key}_strip.png"))

ff("-ss", f"{VOICE_REF[0]:.2f}", "-i", SRC, "-t", f"{VOICE_REF[1] - VOICE_REF[0]:.2f}", "-vn", "-ac", "1", "-ar", "24000",
   "-c:a", "pcm_s16le", f"{IN}/voice_ref.wav")
print("목소리 참고:", f"{IN}/voice_ref.wav")
''')

# ------------------------------------------------------------------ 8. TTS
md(r"""
## 8. TTS로 한국어·영어 음성 만들기

자막 큐마다 음성을 만들어 앞뒤 무음을 자르고, 큐 시작 시각에 놓습니다. 다음 큐 시작 전까지 안 들어가면 그 비율만큼 빠르게 합니다(음높이는 그대로).
표의 **빠르기(배)** 가 1.3을 넘으면 말이 눈에 띄게 빨라진 것입니다. 한국어가 영어보다 길어서 생기는 일이고, 더빙 번역에서 길이를 맞춰야 하는 이유이기도 합니다.

Chatterbox 다국어 모델은 같은 음성 토큰이 두 번 연달아 나오면 말을 강제로 끝냅니다. 그래서 쉼표나 쉼 자리에서 문장이 잘린 채 나올 수 있습니다. 글자 수에 비해 너무 짧게 나오면 시드를 바꿔 최대 `TTS_MAX_TRY`번 다시 만들고, 표에 **시도** 횟수와 **잘림 의심** 여부를 남깁니다.
""")
code(r'''
import json
import time

import pandas as pd
from IPython.display import Audio

job = {
    "segments": {k: {"start": s["start"], "end": s["end"], "cues": s["cues"]} for k, s in SEGMENTS.items()},
    "langs": LANGS,
    "voice_ref": f"{IN}/voice_ref.wav" if VOICE_CLONE else None,
    "seed": TTS_SEED, "cfg_weight": TTS_CFG, "exaggeration": TTS_EXAGGERATION, "temperature": TTS_TEMPERATURE,
    "max_try": TTS_MAX_TRY, "out_dir": IN, "tmp_dir": f"{WORK}/tts_tmp",
}
with open(f"{WORK}/tts_job.json", "w", encoding="utf-8") as f:
    json.dump(job, f, ensure_ascii=False, indent=1)

# 지난 실행 결과를 먼저 지운다. 이번 실행이 중간에 죽었는데 예전 음성으로 MuseTalk 이 도는 일을 막는다.
# tts_fit.json 은 make_tts.py 가 맨 끝에 쓰므로, 이 파일이 있으면 끝까지 돈 것이다.
for p in [f"{IN}/tts_fit.json"] + [f"{IN}/{k}_{lang}_tts.wav" for k in SEGMENTS for lang in ("ko", "en")]:
    if os.path.exists(p):
        os.remove(p)

t0 = time.time()
get_ipython().system(f"cd /content && {NOPP} MPLBACKEND=Agg {TTS_PY} /content/make_tts.py {WORK}/tts_job.json")
print(f"셀 전체 {time.time() - t0:.0f}초")

assert os.path.exists(f"{IN}/tts_fit.json"), "TTS가 끝까지 돌지 않았습니다. 위 출력의 마지막 오류를 보세요."
for key in SEGMENTS:
    for lang in LANGS:
        assert os.path.exists(f"{IN}/{key}_{lang}_tts.wav"), f"{key}_{lang}_tts.wav 가 없습니다. 위 출력의 오류를 보세요."

fit = pd.DataFrame(json.load(open(f"{IN}/tts_fit.json", encoding="utf-8")))
fit.to_csv(f"{OUT}/TTS_길이맞춤.csv", index=False, encoding="utf-8-sig")
display(fit)
fast = fit[fit["빠르기(배)"] > 1.3]
if len(fast):
    print(f"주의: {len(fast)}개 문장을 1.3배 넘게 빠르게 했습니다.")
cut = fit[fit["잘림 의심"]]
if len(cut):
    print(f"주의: {len(cut)}개 문장이 {TTS_MAX_TRY}번 다시 만들어도 짧게 나왔습니다. 문장 끝이 잘렸을 수 있으니 아래에서 들어 보세요.")

for key, seg in SEGMENTS.items():
    for a, label in AUDIOS:
        print(f"{seg['name']} · {label}")
        display(Audio(f"{IN}/{key}_{a}.wav"))
''')

# ------------------------------------------------------------------ 9. MuseTalk
md(r"""
## 9. MuseTalk 립싱크

한 번 실행에 모든 작업(구간 2개 × 소리 2~3개)을 넣어 모델을 한 번만 불러옵니다. 얼굴 위치는 구간마다 처음 한 번만 찾고(`--saved_coord --use_saved_coord`) 소리만 바꿔 다시 씁니다.
원래 스크립트는 작업 중 오류가 나면 `Error occurred during processing` 한 줄만 찍고 다음 작업으로 넘어갑니다. 결과가 없다고 나오면 그 줄 바로 위 로그를 보세요.
""")
code(r'''
import json
import shutil
import subprocess
import sys
import time

sys.path.insert(0, "/content")
import lipsync_tools as lt

RES = f"{MT}/results/compare/v15"
lines = []
for key in SEGMENTS:
    for a, _ in AUDIOS:
        lines += [f"{key}_{a}:",
                  f'  video_path: "{IN}/{key}.mp4"',
                  f'  audio_path: "{IN}/{key}_{a}.wav"',
                  f'  result_name: "{key}_{a}.mp4"']
with open(f"{MT}/configs/inference/compare.yaml", "w") as f:
    f.write("\n".join(lines) + "\n")

# 지난 실행이 남긴 얼굴 좌표 파일을 지운다. 이름이 같으면 다른 영상의 좌표를 그대로 다시 쓰기 때문이다.
for key in SEGMENTS:
    pkl = f"{MT}/results/{key}.pkl"
    if os.path.exists(pkl):
        os.remove(pkl)
shutil.rmtree(f"{MT}/results/compare", ignore_errors=True)

cmd = (f"cd {MT} && {NOPP} MPLBACKEND=Agg {PY} -m scripts.inference --inference_config configs/inference/compare.yaml "
       f"--result_dir results/compare --unet_model_path models/musetalkV15/unet.pth "
       f"--unet_config models/musetalkV15/musetalk.json --version v15 --batch_size {BATCH_SIZE} "
       f"--saved_coord --use_saved_coord" + (" --use_float16" if USE_FP16 else ""))
t0 = time.time()
get_ipython().system(cmd)
print(f"셀 전체 {time.time() - t0:.0f}초")

missing = [f"{key}_{a}.mp4" for key in SEGMENTS for a, _ in AUDIOS if not os.path.exists(f"{RES}/{key}_{a}.mp4")]
assert not missing, f"결과 영상이 없습니다: {missing}. 위 로그에서 Error occurred during processing 앞쪽을 보세요."

COORDS = {}
for key, seg in SEGMENTS.items():
    out = subprocess.run([PY, "-c", "import pickle, json, sys; c = pickle.load(open(sys.argv[1], 'rb')); "
                          "print(json.dumps([[float(v) for v in b] for b in c]))", f"{MT}/results/{key}.pkl"],
                         capture_output=True, text=True, check=True, env=VENV_ENV).stdout
    COORDS[key] = [[int(round(v)) for v in b] for b in json.loads(out)]
    no_face = sum(1 for b in COORDS[key] if not any(b))
    frames = {a: lt.count_frames(f"{RES}/{key}_{a}.mp4") for a, _ in AUDIOS}
    print(f"{seg['name']}: 입력 {len(COORDS[key])}프레임, 얼굴 못 찾음 {no_face}프레임, 결과 프레임 {frames}")
    if no_face:
        print("  경고: 얼굴을 못 찾은 프레임이 있으면 원래 스크립트가 그 프레임을 건너뛰어 결과가 그 자리에서 끊기고 "
              "뒤 프레임 입 모양이 한 칸씩 밀립니다. 구간을 옮기세요.")
    shutil.copy(f"{IN}/{key}.mp4", f"{OUT}/{seg['name']}_원본.mp4")
    for a, label in AUDIOS:
        shutil.copy(f"{RES}/{key}_{a}.mp4", f"{OUT}/{seg['name']}_MuseTalk_{label.replace(' ', '')}.mp4")
        if a != "en_orig":
            shutil.copy(f"{IN}/{key}_{a}.wav", f"{OUT}/{seg['name']}_{label.replace(' ', '')}.wav")
''')

# ------------------------------------------------------------------ 10. 비교 영상
md(r"""
## 10. 비교 영상 만들기

구간마다 `<정면|측면>_비교.mp4` 하나씩 만듭니다. 얼굴이 움직이는 범위를 모두 덮게 잘라 400×400으로 키우고 칸을 나란히 놓습니다.
같은 화면을 소리만 바꿔 영어 원음 → (영어 TTS) → 한국어 TTS 순서로 이어 붙입니다.
""")
code(r'''
import glob
import sys

sys.path.insert(0, "/content")
import lipsync_tools as lt

FONT = "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"
KOREAN_FONT = os.path.exists(FONT)
if not KOREAN_FONT:
    FONT = next(iter(sorted(glob.glob("/usr/share/fonts/truetype/**/*.ttf", recursive=True))), None)
    assert FONT, "글꼴 파일이 하나도 없습니다"
    print("한글 글꼴이 없어 칸 이름을 영어로 씁니다:", FONT)

NAMES_EN = {"원본": "Original", "영어 원음": "EN original audio", "영어 TTS": "EN TTS", "한국어 TTS": "KO TTS"}
def t(s):
    if KOREAN_FONT:
        return s
    for k, v in NAMES_EN.items():
        s = s.replace(k, v)
    return s.replace("지금 소리", "Now playing").replace("노란 테두리 칸", "yellow box").replace("과 같은 소리", " (same audio)")

for key, seg in SEGMENTS.items():
    panels = [f"{IN}/{key}.mp4"] + [f"{RES}/{key}_{a}.mp4" for a, _ in AUDIOS]
    labels = [t("원본")] + [t(f"MuseTalk · {label}") for _, label in AUDIOS]
    passes = []
    for i, (a, label) in enumerate(AUDIOS, start=1):
        active = [0, i] if a == "en_orig" else [i]
        note = "  (원본 칸과 같은 소리)" if a == "en_orig" else ""
        passes.append((t(f"지금 소리: {label}{note}  →  노란 테두리 칸"), f"{IN}/{key}_{a}.wav", active))
    n = min(lt.count_frames(p) for p in panels)
    w, h = lt.video_size(panels[0])
    crop = lt.face_crop_box(COORDS[key], w, h)
    out = f"{OUT}/{seg['name']}_비교.mp4"
    lt.make_compare(panels, labels, passes, crop, n, out, FONT, f"{WORK}/cmp_{key}")
    print(f"{out}  ({n}프레임 × {len(passes)}번, 얼굴 자르기 {crop[0]}px @ ({crop[1]}, {crop[2]}))")
''')

# ------------------------------------------------------------------ 11. 미리 보기
md(r"""
## 11. 미리 보기

VS Code 노트북 출력은 mp4(H.264)를 못 틀어서 WebM으로 바꿔 보여 줍니다. 내려받는 파일은 mp4입니다.
""")
code(r'''
import sys
from base64 import b64encode
from IPython.display import HTML

sys.path.insert(0, "/content")
import lipsync_tools as lt

for key, seg in SEGMENTS.items():
    webm = lt.make_preview_webm(f"{OUT}/{seg['name']}_비교.mp4", f"{WORK}/{key}_preview.webm")
    data = b64encode(open(webm, "rb").read()).decode()
    display(HTML(f"<p><b>{seg['name']}</b></p>"
                 f'<video width="1100" controls><source src="data:video/webm;base64,{data}" type="video/webm"></video>'))
''')

# ------------------------------------------------------------------ 12. 내려받기
md(r"""
## 12. 내려받기

드라이브가 연결돼 있으면 `내 드라이브/립싱크 비교 (2026-12-03)`에 복사합니다. 아니면 zip 내려받기를 시도합니다(Colab 웹에서만 됨).
VS Code에서 드라이브 없이 실행했다면 명령 팔레트 → **Colab: Mount Google Drive to Server...** 후 이 셀만 다시 실행하세요.
""")
code(r'''
import shutil

for f in sorted(os.listdir(OUT)):
    print(f"{os.path.getsize(f'{OUT}/{f}') / 1e6:6.1f}MB  {f}")

DRIVE = "/content/drive/MyDrive"
if os.path.isdir(DRIVE):
    dst = f"{DRIVE}/립싱크 비교 (2026-12-03)"
    shutil.copytree(OUT, dst, dirs_exist_ok=True)
    print("\n드라이브에 복사했습니다:", dst)
else:
    zip_path = shutil.make_archive("/content/lipsync_compare_2026-12-03", "zip", OUT)
    try:
        from google.colab import files
        files.download(zip_path)
        print("\n내려받기 시작:", zip_path)
    except Exception as e:
        print(f"\n내려받기 창을 못 띄웠습니다({type(e).__name__}). 드라이브를 연결한 뒤 이 셀을 다시 실행하세요.")
''')

# ------------------------------------------------------------------ 보는 법
md(r"""
## 보는 법

- 재생 속도를 **0.5배**로 봅니다.
- 3번(영어 TTS) ↔ 4번(한국어 TTS)이 언어만 다른 비교입니다. 2번(영어 원음) ↔ 3번은 TTS·길이 맞춤 때문에 생기는 차이입니다.
- **입술 닫힘**: 영어 m·b·p, 한국어 ㅁ·ㅂ·ㅍ에서 입술이 실제로 붙는지 봅니다. 한국어 품질이 가장 잘 드러나는 곳입니다.
- **모음 모양**: 한국어 ㅗ·ㅜ(입술 둥글게)와 ㅡ·ㅣ(옆으로)가 구분되는지 봅니다. MuseTalk 학습 데이터는 주로 영어·중국어입니다.
- **치아·턱**: 치아가 뭉개지는지, 턱 경계(v1.5는 턱까지 붙임)가 깜빡이는지 봅니다.
- **측면**: 고개를 돌린 쪽 입꼬리가 찌그러지거나 두 겹으로 보이는지 봅니다. MuseTalk은 얼굴을 256×256 정사각형으로 펴서 그리므로 옆얼굴에서 약합니다.
- **쉼 구간**: 한국어 TTS가 일찍 끝난 자리에서 입이 다물린 채 있는지, 원래 입 움직임이 새어 나오지 않는지 봅니다.

## 문제가 생기면

- **3번 끝 확인 줄에서 mmcv·mmpose import 오류**: 3번 셀을 한 번 더 돌립니다. 그래도 나면 런타임을 새로 시작한 뒤 2번부터 돌립니다.
- **4번에서 chatterbox 설치·import 오류**: 4번 셀 출력 마지막 20줄을 그대로 붙여 주세요. `/content/tts_env`를 지우고(`!rm -rf /content/tts_env`) 다시 돌려 볼 수 있습니다.
- **CUDA error: no kernel image is available**: GPU가 torch 2.0.1이 모르는 세대입니다. L4·T4·A100으로 바꿉니다.
- **9번 얼굴 못 찾음 경고, 결과 영상이 중간에 끊김**: 장면 전환이나 무대 전경이 섞인 구간입니다. 2번 설정에서 한 장면 안으로 구간을 옮깁니다.
- **79999_iter.pth 받기 실패**: 구글 드라이브와 Hugging Face 사본이 둘 다 막힌 경우입니다. 다른 곳에서 받아 `/content/MuseTalk/models/face-parse-bisent/`에 올립니다.
- **8번 표의 빠르기가 1.5배 이상**: 번역문이 길어 말이 너무 빨라진 것입니다. 2번 설정의 `ko` 문장을 줄이면 됩니다.
""")

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "L4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
OUT_NB.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("저장:", OUT_NB, len(cells), "칸")
for key, seg in segments.items():
    print(key, seg["start"], seg["end"], [(c["start"], c["ko"]) for c in seg["cues"]])
