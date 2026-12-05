"""LatentSync 1.5 를 1.6 과 같은 입력으로 돌리고, MuseTalk / LatentSync 1.5 / LatentSync 1.6 세 줄 비교 영상과 SyncNet 점수를 만든다.

먼저 노트북(TED), latentsync_compare.py(TED 1.6), clip_compare.py configs/sebasi.json(세바시) 가 끝나 있어야 한다.
실행: D:\\musetalk\\nb_env\\Scripts\\python.exe ls15_compare.py [run,grid,focus,sync]

LatentSync 1.5 = configs/unet/stage2.yaml(256) + checkpoints_v15/latentsync_unet.pt (HF ByteDance/LatentSync-1.5).
나머지(20단계, guidance 1.5, DeepCache, 시드, 얼굴 기준)는 1.6 실행과 같다.
focus: 측면 한국어 TTS 의 10.0~14.8초(드라이브 '측면_..._3_한국어TTS_3of3' 과 같은 자리, TTS 가 원래 말 길이와 비슷한 곳)만 따로 자른 세 줄 비교와 점수.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
import latentsync_compare as lc  # noqa: E402

lt = lc.lt
W = f"{HERE}/work"
OUT = f"{W}/out_ls15"
os.makedirs(OUT, exist_ok=True)
LS15 = ["--config", "configs/unet/stage2.yaml", "--ckpt", "checkpoints_v15/latentsync_unet.pt"]

TED_AUD = [("en_orig", "영어 원음"), ("en_tts", "영어 TTS"), ("ko_tts", "한국어 TTS")]
SEB_AUD = [("ko_orig", "한국어 원음"), ("ko_tts", "한국어 TTS"), ("en_tts", "영어 TTS")]
CLIPS = {  # 이름: (입력 영상, 소리 폴더, 소리 목록, MuseTalk 결과 폴더, 1.6 결과 폴더, 1.5 결과 폴더, 얼굴 좌표 키)
    "정면": (f"{W}/in/front.mp4", f"{W}/in", "front", TED_AUD, f"{lc.MT}/results/compare/v15", f"{W}/latentsync", f"{W}/latentsync15"),
    "측면": (f"{W}/in/side.mp4", f"{W}/in", "side", TED_AUD, f"{lc.MT}/results/compare/v15", f"{W}/latentsync", f"{W}/latentsync15"),
    "세바시": (f"{W}/sebasi/in/sebasi.mp4", f"{W}/sebasi/in", "sebasi", SEB_AUD, f"{lc.MT}/results/sebasi/v15",
             f"{W}/sebasi/latentsync", f"{W}/sebasi/latentsync15"),
}


def run_all():
    rows = []
    for name, (video, adir, key, auds, _, _, d15) in CLIPS.items():
        os.makedirs(d15, exist_ok=True)
        for a, label in auds:
            out, work = f"{d15}/{key}_{a}.mp4", f"{d15}/tmp_{key}_{a}"
            if not (os.path.exists(out) and os.path.exists(f"{work}/progress.json")):
                os.makedirs(work, exist_ok=True)
                t0 = time.time()
                with open(f"{work}/run.log", "w", encoding="utf-8") as log:
                    rc = subprocess.call([lc.LS_PY, lc.LS_RUN, "--video", video, "--audio", f"{adir}/{key}_{a}.wav",
                                          "--out", out, "--work", work, *LS15], stdout=log, stderr=subprocess.STDOUT, env=lc.ENV)
                assert rc == 0 and os.path.exists(out), f"LatentSync 1.5 실패 {key}_{a}, {work}/run.log"
                print(f"{key}_{a}: {time.time() - t0:.0f}초", flush=True)
            p = json.load(open(f"{work}/progress.json", encoding="utf-8"))
            rows.append({"작업": f"{key}_{a}", "프레임": p["frames_total"], "입 합성": p["frames_synced"],
                         "원본 통과": p["frames_passthrough"], "최대 VRAM(GB)": p.get("max_vram_gb"), "걸린 초": p.get("elapsed_s")})
            print(rows[-1], flush=True)
    with open(f"{OUT}/LatentSync15_프레임_VRAM.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)


def coords(key):
    out = subprocess.run([lc.MT_PY, "-c", "import pickle, json, sys; c = pickle.load(open(sys.argv[1], 'rb')); "
                          "print(json.dumps([[float(v) for v in b] for b in c]))", f"{lc.MT}/results/{key}.pkl"],
                         capture_output=True, text=True, check=True, env=lc.ENV).stdout
    return [[int(round(v)) for v in b] for b in json.loads(out)]


def grid_rows(name, sel=None):
    video, adir, key, auds, dmt, d16, d15 = CLIPS[name]
    auds = [x for x in auds if sel is None or x[0] in sel]
    rows = []
    for model, d in (("MuseTalk", dmt), ("LatentSync 1.5", d15), ("LatentSync 1.6", d16)):
        rows.append([(video, "원본")] + [(f"{d}/{key}_{a}.mp4", f"{model} · {label}") for a, label in auds])
    return rows, auds


def grids():
    for name in CLIPS:
        video, adir, key, _, _, _, _ = CLIPS[name]
        rows, auds = grid_rows(name)
        passes = []
        for i, (a, label) in enumerate(auds, start=1):
            active = {(r, i) for r in range(3)} | ({(r, 0) for r in range(3)} if a.endswith("_orig") else set())
            note = "  (원본 칸과 같은 소리)" if a.endswith("_orig") else ""
            passes.append((f"지금 소리: {label}{note}  →  노란 테두리 칸", f"{adir}/{key}_{a}.wav", active))
        n = min(lt.count_frames(p) for row in rows for p, _ in row)
        w, h = lt.video_size(video)
        crop = lt.face_crop_box(coords(key), w, h)
        dst = f"{OUT}/{name}_비교_MuseTalk_LS15_LS16.mp4"
        lc.make_grid(rows, passes, crop, n, dst, f"{W}/tmp/grid3_{key}")
        print(f"{dst} ({n}프레임 x {len(passes)}번, {os.path.getsize(dst) / 1e6:.1f}MB)", flush=True)


FOCUS = (10.0, 14.8)  # 측면 구간 안의 초


def focus():
    """측면 한국어 TTS 10.0~14.8초만 잘라 세 줄 비교(원본 칸은 원래 영어 입) + 점수용 조각."""
    video, adir, key, _, dmt, d16, d15 = CLIPS["측면"]
    a, b = FOCUS
    fd = f"{W}/tmp/focus"
    os.makedirs(fd, exist_ok=True)

    def cut(src, dst, audio=None):
        cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{a}", "-i", src]
        if audio:
            cmd += ["-ss", f"{a}", "-i", audio, "-map", "0:v", "-map", "1:a"]
        cmd += ["-t", f"{b - a}", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", dst]
        subprocess.run(cmd, check=True)
        return dst

    ko = f"{adir}/{key}_ko_tts.wav"
    clips = {"orig": cut(video, f"{fd}/orig.mp4"),
             "ko_audio": cut(video, f"{fd}/ko_audio_only.wav.mp4", ko),
             "mt": cut(f"{dmt}/{key}_ko_tts.mp4", f"{fd}/musetalk_ko.mp4"),
             "ls15": cut(f"{d15}/{key}_ko_tts.mp4", f"{fd}/ls15_ko.mp4"),
             "ls16": cut(f"{d16}/{key}_ko_tts.mp4", f"{fd}/ls16_ko.mp4")}
    ko_cut = f"{fd}/ko_tts_cut.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a}", "-i", ko, "-t", f"{b - a}", ko_cut], check=True)
    rows = [[(clips["orig"], "원본(영어 입)"), (clips["mt"], "MuseTalk · 한국어 TTS")],
            [(clips["orig"], "원본(영어 입)"), (clips["ls15"], "LatentSync 1.5 · 한국어 TTS")],
            [(clips["orig"], "원본(영어 입)"), (clips["ls16"], "LatentSync 1.6 · 한국어 TTS")]]
    passes = [("측면 한국어 TTS 10.0~14.8초 (원래 말 길이와 비슷한 곳)", ko_cut, {(0, 1), (1, 1), (2, 1)})]
    n = min(lt.count_frames(p) for row in rows for p, _ in row)
    w, h = lt.video_size(video)
    cs = coords(key)
    crop = lt.face_crop_box(cs[int(a * 25):int(b * 25)], w, h)
    dst = f"{OUT}/측면_한국어TTS_10-14.8초_세모델.mp4"
    lc.make_grid(rows, passes, crop, n, dst, f"{fd}/grid", panel=480)
    print(f"{dst} ({n}프레임, {os.path.getsize(dst) / 1e6:.1f}MB)", flush=True)
    return clips


def sync():
    jobs = []
    for name, (video, adir, key, auds, dmt, d16, d15) in CLIPS.items():
        for a, label in auds:
            jobs.append({"name": f"{name} LatentSync 1.5 {label}", "video": f"{d15}/{key}_{a}.mp4"})
    fd = f"{W}/tmp/focus"
    jobs += [{"name": "측면 10~14.8초 원본(영어 원음)", "video": f"{fd}/orig.mp4"},
             {"name": "측면 10~14.8초 대조군: 원본 입+한국어TTS", "video": f"{fd}/ko_audio_only.wav.mp4"},
             {"name": "측면 10~14.8초 MuseTalk 한국어TTS", "video": f"{fd}/musetalk_ko.mp4"},
             {"name": "측면 10~14.8초 LatentSync 1.5 한국어TTS", "video": f"{fd}/ls15_ko.mp4"},
             {"name": "측면 10~14.8초 LatentSync 1.6 한국어TTS", "video": f"{fd}/ls16_ko.mp4"}]
    jf = f"{W}/sync/jobs_ls15.json"
    with open(jf, "w", encoding="utf-8") as f:
        json.dump(jobs, f, ensure_ascii=False, indent=1)
    with open(f"{W}/sync/sync_ls15.log", "w", encoding="utf-8") as log:
        rc = subprocess.call([lc.LS_PY, f"{HERE}/sync_eval.py", jf, f"{OUT}/SyncNet_LS15_및_측면구간.csv"],
                             stdout=log, stderr=subprocess.STDOUT, env=lc.ENV)
    assert rc == 0, "SyncNet 실패"
    print(open(f"{OUT}/SyncNet_LS15_및_측면구간.csv", encoding="utf-8-sig").read(), flush=True)


if __name__ == "__main__":
    t0 = time.time()
    for s in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["run", "focus", "grid", "sync"]):
        print(f"== {s} ({time.time() - t0:.0f}초)", flush=True)
        {"run": run_all, "grid": grids, "focus": focus, "sync": sync}[s]()
    print(f"끝 {time.time() - t0:.0f}초")
