#!/bin/bash
# Colab-like Ubuntu 22.04 (ffmpeg 4.4) test of every non-GPU notebook cell.
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get -qq update >/dev/null
apt-get -qq install -y python3 python3-pip ffmpeg fonts-nanum >/dev/null 2>&1
pip3 -q install numpy pandas pillow ipython 2>&1 | grep -v -i warning || true
ffmpeg -version | head -1
python3 --version

mkdir -p /content/MuseTalk/configs/inference /content/MuseTalk/scripts /content/mt_env/bin /content/tts_env/bin
cp /proj/ted.mp4 /content/ted.mp4
cp /proj/musetalk15_en_ko_compare_colab.ipynb /content/nb.ipynb
cp /test/fake_inference.py /content/MuseTalk/scripts/inference.py
touch /content/MuseTalk/scripts/__init__.py
printf '#!/bin/bash\nexec python3 "$@"\n' > /content/mt_env/bin/python
printf '#!/bin/bash\nPYTHONPATH=/test/stubs exec python3 "$@"\n' > /content/tts_env/bin/python
chmod +x /content/mt_env/bin/python /content/tts_env/bin/python

cd /content
python3 /test/nbtest.py /content/nb.ipynb

echo; echo "== outputs"
ls -la /content/out
for f in /content/out/*.mp4; do
  printf '%s  ' "$(basename "$f")"
  ffprobe -v error -show_entries format=duration:stream=codec_name,width,height,nb_frames -of compact=p=0:nk=1 "$f" | tr '\n' ' '
  echo
done
for f in /content/out/*.wav /content/in/*_tts.wav; do
  printf '%s  ' "$(basename "$f")"; ffprobe -v error -show_entries format=duration -of csv=p=0 "$f"
done
rm -rf /test/result && mkdir -p /test/result
cp /content/out/*비교.mp4 /content/work/*_preview.webm /content/work/*_strip.png /test/result/
cp /content/in/front_ko_tts.wav /content/in/side_ko_tts.wav /test/result/
echo "== tts_fit retry columns"
python3 -c "
import json
for r in json.load(open('/content/in/tts_fit.json', encoding='utf-8')):
    print(r['구간'], r['언어'], r['시도'], r['잘림 의심'], r['강제 종료'], r['TTS 길이(초)'], r['문장'][:20])
"
ls -la /content/work/*_preview.webm
