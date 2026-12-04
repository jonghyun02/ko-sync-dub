#!/bin/bash
# Run the notebook's two %%bash install cells for real (Ubuntu 22.04, no GPU) and check imports.
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get -qq update >/dev/null
apt-get -qq install -y python3 python3-pip git curl libgl1 libglib2.0-0 >/dev/null 2>&1  # Colab 이미지에는 기본으로 있음
mkdir -p /content
cp -r /proj/MuseTalk /content/MuseTalk
git config --global --add safe.directory /content/MuseTalk
export MT_COMMIT=c7513c27150a86d8c11222a5058940269fd06196
# Colab kernel exports this; child processes inherit it (the original failure)
export MPLBACKEND=module://matplotlib_inline.backend_inline

python3 - <<'EOF'
import json
nb = json.load(open("/proj/musetalk15_en_ko_compare_colab.ipynb", encoding="utf-8"))
codes = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
         for c in nb["cells"] if c["cell_type"] == "code"]
mt = codes[2]
tts = codes[3]
assert mt.startswith("%%bash") and "mt_env" in mt, mt[:80]
assert tts.startswith("%%bash") and "tts_env" in tts, tts[:80]
open("/tmp/cell_mt.sh", "w").write(mt.split("\n", 1)[1])
# test-only change: CPU torch build for the TTS env (same version), to skip 3GB of CUDA wheels
tts = tts.split("\n", 1)[1].replace('uv pip install -q --python /content/tts_env/bin/python chatterbox-tts',
                                    'uv pip install -q --torch-backend cpu --python /content/tts_env/bin/python chatterbox-tts')
assert "--torch-backend cpu" in tts
open("/tmp/cell_tts.sh", "w").write(tts)
EOF

echo "===== CELL 3 (MuseTalk install) ====="
t0=$(date +%s); bash /tmp/cell_mt.sh; echo "cell 3 ok in $(( $(date +%s) - t0 ))s"
/content/mt_env/bin/python -c "import setuptools, pkg_resources; print('mt_env setuptools', setuptools.__version__)"

export MPLBACKEND=Agg  # 노트북 2번 설정 셀이 하는 것과 같음
echo "===== MuseTalk extra import checks (no weights) ====="
cd /content/MuseTalk
/content/mt_env/bin/python - <<'EOF'
import musetalk.utils.utils, musetalk.utils.blending, musetalk.utils.audio_processor
from musetalk.utils.face_parsing import FaceParsing
from mmpose.apis import init_model
m = init_model("./musetalk/utils/dwpose/rtmpose-l_8xb32-270e_coco-ubody-wholebody-384x288.py", None, device="cpu")
print("DWPose config builds:", type(m).__name__)
import omegaconf, transformers, diffusers, librosa, cv2
print("transformers", transformers.__version__, "diffusers", diffusers.__version__, "cv2", cv2.__version__)
EOF
/content/mt_env/bin/huggingface-cli --help >/dev/null && echo "huggingface-cli ok"
/content/mt_env/bin/gdown --help >/dev/null && echo "gdown ok"

echo "===== CELL 4 (TTS install, CPU torch for test) ====="
cd /content
t0=$(date +%s); bash /tmp/cell_tts.sh; echo "cell 4 ok in $(( $(date +%s) - t0 ))s"
/content/tts_env/bin/python - <<'EOF'
import perth
from chatterbox.models.tokenizers.tokenizer import korean_normalize
print("perth watermarker:", perth.PerthImplicitWatermarker)
print("korean_normalize ok:", len(korean_normalize("그릿은 인생을 마라톤처럼")))
EOF
echo "ENV TEST DONE"
