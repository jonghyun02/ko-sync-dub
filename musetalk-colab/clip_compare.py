"""영상 한 구간을 노트북과 같은 방법으로 비교한다: TTS -> MuseTalk 1.5 -> LatentSync 1.6 -> 2줄 비교 영상 -> SyncNet 점수.

노트북(musetalk15_en_ko_compare_local.ipynb)과 같은 설정을 쓴다: 25fps 로 자름, Chatterbox(cfg 0, 시드 1234, 목소리 맞춤),
MuseTalk 은 inference_safe(--saved_coord, fp16, batch 8), LatentSync 은 D:\\latensync\\tools\\run_long.py(공식 설정).
원음 언어를 config 의 orig_lang 으로 받아서 한국어 원본(세바시 등)에도 쓴다. 소리 칸: 원음, 원음 언어 TTS, 다른 언어 TTS.

실행: D:\\musetalk\\nb_env\\Scripts\\python.exe clip_compare.py <config.json>
config: {"name", "src", "start", "end", "voice_ref": [시작, 끝], "orig_lang": "ko"|"en", "title",
         "cues": [{"start", "end", "ko", "en"}, ...]}  (시각은 원본 영상 기준 초)
결과: work/<name>/out
"""
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
import latentsync_compare as lc  # noqa: E402  (make_grid, lt, 경로 상수)

lt = lc.lt
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
NAME = cfg["name"]
RUN = f"{HERE}/work/{NAME}"
IN, OUT, TMP = f"{RUN}/in", f"{RUN}/out", f"{RUN}/tmp"
for d in (IN, OUT, TMP):
    os.makedirs(d, exist_ok=True)
KEY = NAME  # MuseTalk 얼굴 좌표 파일 이름(results/<KEY>.pkl)도 이것
LANG_NAME = {"ko": "한국어", "en": "영어"}
orig, other = cfg["orig_lang"], ("en" if cfg["orig_lang"] == "ko" else "ko")
AUDIOS = [(f"{orig}_orig", f"{LANG_NAME[orig]} 원음"), (f"{orig}_tts", f"{LANG_NAME[orig]} TTS"),
          (f"{other}_tts", f"{LANG_NAME[other]} TTS")]
TTS_PY = "D:/musetalk/tts_env/Scripts/python.exe"
ENV = lc.ENV
ENV.update(MPLBACKEND="Agg", PYTHONUTF8="1")


def ff(*args):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *map(str, args)], check=True)


def step_cut():
    s, e = cfg["start"], cfg["end"]
    ff("-ss", f"{s:.3f}", "-i", cfg["src"], "-t", f"{e - s:.3f}", "-r", "25",
       "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", f"{IN}/{KEY}.mp4")
    ff("-ss", f"{s:.3f}", "-i", cfg["src"], "-t", f"{e - s:.3f}", "-vn", "-ac", "1", "-ar", "44100",
       "-c:a", "pcm_s16le", f"{IN}/{KEY}_{orig}_orig.wav")
    a, b = cfg["voice_ref"]
    ff("-ss", f"{a:.2f}", "-i", cfg["src"], "-t", f"{b - a:.2f}", "-vn", "-ac", "1", "-ar", "24000",
       "-c:a", "pcm_s16le", f"{IN}/voice_ref.wav")
    print(f"자름: {lt.count_frames(f'{IN}/{KEY}.mp4')}프레임", flush=True)


def step_tts():
    job = {"segments": {KEY: {"start": cfg["start"], "end": cfg["end"], "cues": cfg["cues"]}},
           "langs": ["ko", "en"], "voice_ref": f"{IN}/voice_ref.wav", "seed": 1234,
           "cfg_weight": {"en": 0.0, "ko": 0.0}, "exaggeration": 0.5, "temperature": 0.8, "max_try": 4,
           "out_dir": IN, "tmp_dir": f"{TMP}/tts_tmp"}
    with open(f"{TMP}/tts_job.json", "w", encoding="utf-8") as f:
        json.dump(job, f, ensure_ascii=False, indent=1)
    if os.path.exists(f"{IN}/tts_fit.json"):
        os.remove(f"{IN}/tts_fit.json")
    with open(f"{TMP}/tts.log", "w", encoding="utf-8") as log:
        rc = subprocess.call([TTS_PY, f"{lc.TOOLS}/make_tts.py", f"{TMP}/tts_job.json"], cwd=lc.TOOLS,
                             stdout=log, stderr=subprocess.STDOUT, env=ENV)
    assert rc == 0 and os.path.exists(f"{IN}/tts_fit.json"), f"TTS 실패, {TMP}/tts.log 확인"
    fit = json.load(open(f"{IN}/tts_fit.json", encoding="utf-8"))
    for r in fit:
        print(r["언어"], r["자리(초)"], r["TTS 길이(초)"], r["빠르기(배)"], r["잘림 의심"], r["문장"], flush=True)
    with open(f"{OUT}/TTS_길이맞춤.json", "w", encoding="utf-8") as f:
        json.dump(fit, f, ensure_ascii=False, indent=1)


def step_musetalk():
    res = f"{lc.MT}/results/{NAME}/v15"
    lines = []
    for a, _ in AUDIOS:
        lines += [f"{KEY}_{a}:", f'  video_path: "{IN}/{KEY}.mp4"', f'  audio_path: "{IN}/{KEY}_{a}.wav"',
                  f'  result_name: "{KEY}_{a}.mp4"']
    yaml = f"{lc.MT}/configs/inference/{NAME}.yaml"
    with open(yaml, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    pkl = f"{lc.MT}/results/{KEY}.pkl"
    if os.path.exists(pkl):
        os.remove(pkl)
    shutil.rmtree(f"{lc.MT}/results/{NAME}", ignore_errors=True)
    with open(f"{TMP}/musetalk.log", "w", encoding="utf-8") as log:
        rc = subprocess.call([lc.MT_PY, "-m", "scripts.inference_safe", "--inference_config", f"configs/inference/{NAME}.yaml",
                              "--result_dir", f"results/{NAME}", "--unet_model_path", "models/musetalkV15/unet.pth",
                              "--unet_config", "models/musetalkV15/musetalk.json", "--version", "v15", "--batch_size", "8",
                              "--saved_coord", "--use_saved_coord", "--use_float16"],
                             cwd=lc.MT, stdout=log, stderr=subprocess.STDOUT, env=ENV)
    missing = [a for a, _ in AUDIOS if not os.path.exists(f"{res}/{KEY}_{a}.mp4")]
    assert rc == 0 and not missing, f"MuseTalk 실패 {missing}, {TMP}/musetalk.log 확인"
    no_face = [ln.strip() for ln in open(f"{TMP}/musetalk.log", encoding="utf-8", errors="replace") if "[safe]" in ln]
    print("MuseTalk:", no_face, flush=True)
    for a, label in AUDIOS:
        shutil.copy(f"{res}/{KEY}_{a}.mp4", f"{OUT}/MuseTalk_{label.replace(' ', '')}.mp4")
    return res


def step_latentsync():
    for a, label in AUDIOS:
        out, work = f"{RUN}/latentsync/{KEY}_{a}.mp4", f"{RUN}/latentsync/tmp_{a}"
        os.makedirs(work, exist_ok=True)
        t0 = time.time()
        with open(f"{work}/run.log", "w", encoding="utf-8") as log:
            rc = subprocess.call([lc.LS_PY, lc.LS_RUN, "--video", f"{IN}/{KEY}.mp4", "--audio", f"{IN}/{KEY}_{a}.wav",
                                  "--out", out, "--work", work], stdout=log, stderr=subprocess.STDOUT, env=ENV)
        assert rc == 0 and os.path.exists(out), f"LatentSync 실패 {a}, {work}/run.log 확인"
        prog = json.load(open(f"{work}/progress.json", encoding="utf-8"))
        print(f"LatentSync {a}: {time.time() - t0:.0f}초, 입 합성 {prog['frames_synced']}/{prog['frames_total']}", flush=True)
        shutil.copy(out, f"{OUT}/LatentSync_{label.replace(' ', '')}.mp4")


def step_compare(res):
    src = f"{IN}/{KEY}.mp4"
    rows = [[(src, "원본")] + [(f"{res}/{KEY}_{a}.mp4", f"MuseTalk · {label}") for a, label in AUDIOS],
            [(src, "원본")] + [(f"{RUN}/latentsync/{KEY}_{a}.mp4", f"LatentSync · {label}") for a, label in AUDIOS]]
    passes = []
    for i, (a, label) in enumerate(AUDIOS, start=1):
        active = {(0, i), (1, i)} | ({(0, 0), (1, 0)} if a.endswith("_orig") else set())
        note = "  (원본 칸과 같은 소리)" if a.endswith("_orig") else ""
        passes.append((f"지금 소리: {label}{note}  →  노란 테두리 칸", f"{IN}/{KEY}_{a}.wav", active))
    n = min(lt.count_frames(p) for row in rows for p, _ in row)
    w, h = lt.video_size(src)
    out = subprocess.run([lc.MT_PY, "-c", "import pickle, json, sys; c = pickle.load(open(sys.argv[1], 'rb')); "
                          "print(json.dumps([[float(v) for v in b] for b in c]))", f"{lc.MT}/results/{KEY}.pkl"],
                         capture_output=True, text=True, check=True, env=ENV).stdout
    crop = lt.face_crop_box([[int(round(v)) for v in b] for b in json.loads(out)], w, h)
    dst = f"{OUT}/{cfg.get('title', NAME)}_비교_MuseTalk_LatentSync.mp4"
    lc.make_grid(rows, passes, crop, n, dst, f"{TMP}/grid")
    print(f"비교 영상: {dst} ({n}프레임 x {len(passes)}번)", flush=True)


def step_sync(res):
    jobs = [{"name": f"원본({LANG_NAME[orig]} 원음)", "video": f"{IN}/{KEY}.mp4"}]
    for a, label in AUDIOS[1:]:
        jobs.append({"name": f"대조군: 원본 입+{label}", "video": f"{IN}/{KEY}.mp4", "audio": f"{IN}/{KEY}_{a}.wav"})
    for a, label in AUDIOS:
        jobs.append({"name": f"MuseTalk {label}", "video": f"{res}/{KEY}_{a}.mp4"})
        jobs.append({"name": f"LatentSync {label}", "video": f"{RUN}/latentsync/{KEY}_{a}.mp4"})
    for a, label in AUDIOS[1:]:  # 원래 입이 새어 나오는지: TTS 로 만든 영상에 원음을 붙여 잰다
        jobs.append({"name": f"새어 나옴: MuseTalk {label} 영상+원음", "video": f"{res}/{KEY}_{a}.mp4",
                     "audio": f"{IN}/{KEY}_{orig}_orig.wav"})
        jobs.append({"name": f"새어 나옴: LatentSync {label} 영상+원음", "video": f"{RUN}/latentsync/{KEY}_{a}.mp4",
                     "audio": f"{IN}/{KEY}_{orig}_orig.wav"})
    with open(f"{TMP}/sync_jobs.json", "w", encoding="utf-8") as f:
        json.dump(jobs, f, ensure_ascii=False, indent=1)
    with open(f"{TMP}/sync.log", "w", encoding="utf-8") as log:
        rc = subprocess.call([lc.LS_PY, f"{HERE}/sync_eval.py", f"{TMP}/sync_jobs.json", f"{OUT}/SyncNet_점수.csv"],
                             stdout=log, stderr=subprocess.STDOUT, env=ENV)
    assert rc == 0, f"SyncNet 실패, {TMP}/sync.log 확인"
    print(open(f"{OUT}/SyncNet_점수.csv", encoding="utf-8-sig").read(), flush=True)


if __name__ == "__main__":
    t0 = time.time()
    steps = sys.argv[2].split(",") if len(sys.argv) > 2 else ["cut", "tts", "musetalk", "latentsync", "compare", "sync"]
    res = f"{lc.MT}/results/{NAME}/v15"
    for s in steps:
        print(f"== {s} ({time.time() - t0:.0f}초)", flush=True)
        if s == "cut":
            step_cut()
        elif s == "tts":
            step_tts()
        elif s == "musetalk":
            res = step_musetalk()
        elif s == "latentsync":
            step_latentsync()
        elif s == "compare":
            step_compare(res)
        elif s == "sync":
            step_sync(res)
    print(f"끝 {time.time() - t0:.0f}초")
