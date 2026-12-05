"""LatentSync 1.6 으로 노트북과 같은 6개 작업(구간 2개 x 소리 3개)을 돌리고, MuseTalk 결과와 2줄 비교 영상을 만든다.

먼저 musetalk15_en_ko_compare_local.ipynb 를 끝까지 돌려야 한다(work/in 의 25fps 영상·소리, MuseTalk 결과, 얼굴 좌표를 씀).
실행: D:\\musetalk\\nb_env\\Scripts\\python.exe latentsync_compare.py

LatentSync 은 D:\\latensync 의 실행기 tools\\run_long.py 를 그대로 쓴다
(공식 inference.sh 설정: stage2_512, 20단계, guidance 1.5, DeepCache, 얼굴 기준 50/80px).
결과: work/out/<정면|측면>_LatentSync_<소리>.mp4, work/out/<정면|측면>_비교_MuseTalk_LatentSync.mp4
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

BASE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
RUN = f"{BASE}/work"
IN, OUT, WORK, TOOLS = f"{RUN}/in", f"{RUN}/out", f"{RUN}/tmp", f"{RUN}/tools"
LS_DIR = f"{RUN}/latentsync"
MT = "D:/musetalk/MuseTalk"
MT_PY = f"{MT}/.venv/Scripts/python.exe"
RES = f"{MT}/results/compare/v15"
LS_PY = "D:/latensync/LatentSync/.venv/Scripts/python.exe"
LS_RUN = "D:/latensync/tools/run_long.py"
FONT = "C:/Windows/Fonts/malgunbd.ttf"

SEGMENTS = {"front": "정면", "side": "측면"}
AUDIOS = [("en_orig", "영어 원음"), ("en_tts", "영어 TTS"), ("ko_tts", "한국어 TTS")]

sys.path.insert(0, TOOLS)
import lipsync_tools as lt  # noqa: E402

ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
ENV.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", HF_HUB_DISABLE_SYMLINKS_WARNING="1")


def latentsync_all():
    os.makedirs(LS_DIR, exist_ok=True)
    rows = []
    for key in SEGMENTS:
        for a, label in AUDIOS:
            out = f"{LS_DIR}/{key}_{a}.mp4"
            work = f"{LS_DIR}/tmp_{key}_{a}"
            if os.path.exists(out) and os.path.exists(f"{work}/progress.json"):
                print("이미 있음:", out)
            else:
                os.makedirs(work, exist_ok=True)
                t0 = time.time()
                with open(f"{work}/run.log", "w", encoding="utf-8") as log:
                    rc = subprocess.call([LS_PY, LS_RUN, "--video", f"{IN}/{key}.mp4", "--audio", f"{IN}/{key}_{a}.wav",
                                          "--out", out, "--work", work], stdout=log, stderr=subprocess.STDOUT, env=ENV)
                print(f"{key}_{a}: 종료 코드 {rc}, {time.time() - t0:.0f}초", flush=True)
                if rc != 0 or not os.path.exists(out):
                    print(open(f"{work}/run.log", encoding="utf-8", errors="replace").read()[-3000:])
                    raise SystemExit(f"LatentSync 실패: {key}_{a}")
            prog = json.load(open(f"{work}/progress.json", encoding="utf-8"))
            rows.append({"작업": f"{key}_{a}", "프레임": prog.get("frames_total"), "입 합성": prog.get("frames_synced"),
                         "원본 통과(얼굴 못 찾음)": prog.get("frames_passthrough")})
            shutil.copy(out, f"{OUT}/{SEGMENTS[key]}_LatentSync_{label.replace(' ', '')}.mp4")
    for r in rows:
        print(r)
    with open(f"{OUT}/LatentSync_프레임.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    return rows


def coords(key):
    out = subprocess.run([MT_PY, "-c", "import pickle, json, sys; c = pickle.load(open(sys.argv[1], 'rb')); "
                          "print(json.dumps([[float(v) for v in b] for b in c]))", f"{MT}/results/{key}.pkl"],
                         capture_output=True, text=True, check=True, env=ENV).stdout
    return [[int(round(v)) for v in b] for b in json.loads(out)]


def make_grid(rows, passes, crop, n_frames, out_path, tmp_dir, fps=25, panel=400, bar=46, foot=56):
    """rows: [[(영상, 칸 이름), ...], ...] 줄마다 같은 칸 수. passes: [(아래 자막, 소리, {(줄, 칸), ...}), ...]
    lt.make_compare 의 2줄 판. 글꼴·글자 파일은 tmp_dir 기준 상대 경로(윈도우 'D:' 콜론 문제)."""
    os.makedirs(tmp_dir, exist_ok=True)
    shutil.copy(FONT, f"{tmp_dir}/font.ttf")
    s, cx, cy = crop
    dur = n_frames / fps
    inputs, label_of = [], []
    for r, row in enumerate(rows):
        for c, (path, text) in enumerate(row):
            name = f"label_{r}_{c}.txt"
            with open(f"{tmp_dir}/{name}", "w", encoding="utf-8") as f:
                f.write(text)
            inputs.append(path)
            label_of.append((r, c, name))
    parts = []
    for k, (caption, audio, active) in enumerate(passes):
        with open(f"{tmp_dir}/caption_{k}.txt", "w", encoding="utf-8") as f:
            f.write(caption)
        graph = []
        for i, (r, c, name) in enumerate(label_of):
            chain = (f"[{i}:v]trim=end_frame={n_frames},setpts=PTS-STARTPTS,"
                     f"crop={s}:{s}:{cx}:{cy},scale={panel}:{panel}:flags=lanczos,setsar=1,"
                     f"pad={panel}:{panel + bar}:0:{bar}:color=black,"
                     f"drawtext=fontfile=font.ttf:textfile={name}:fontcolor=white:fontsize=24:"
                     f"x=(w-text_w)/2:y=({bar}-text_h)/2")
            if (r, c) in active:
                chain += f",drawbox=x=0:y={bar}:w={panel}:h={panel}:color=yellow:t=6"
            graph.append(chain + f"[p{i}]")
        ncol = len(rows[0])
        for r in range(len(rows)):
            graph.append("".join(f"[p{r * ncol + c}]" for c in range(ncol)) + f"hstack=inputs={ncol}[r{r}]")
        graph.append("".join(f"[r{r}]" for r in range(len(rows))) + f"vstack=inputs={len(rows)},"
                     f"pad=iw:ih+{foot}:0:0:color=black,"
                     f"drawtext=fontfile=font.ttf:textfile=caption_{k}.txt:fontcolor=yellow:fontsize=26:"
                     f"x=(w-text_w)/2:y=h-{foot}+({foot}-text_h)/2[v]")
        graph.append(f"[{len(inputs)}:a]aresample=48000,apad,atrim=0:{dur:.4f},asetpts=PTS-STARTPTS[a]")
        part = f"{tmp_dir}/part_{k}.mp4"
        cmd = ["ffmpeg", "-y", "-v", "error"]
        for p in inputs:
            cmd += ["-i", p]
        cmd += ["-i", audio, "-filter_complex", ";".join(graph), "-map", "[v]", "-map", "[a]",
                "-r", str(fps), "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "160k", "-ac", "1", "-ar", "48000", part]
        subprocess.run(cmd, check=True, cwd=tmp_dir)
        parts.append(part)
    with open(f"{tmp_dir}/parts.txt", "w", encoding="utf-8") as f:
        f.writelines(f"file '{p}'\n" for p in parts)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", f"{tmp_dir}/parts.txt",
                    "-c", "copy", "-movflags", "+faststart", out_path], check=True)
    return out_path


def compare_all():
    for key, name in SEGMENTS.items():
        mt = [f"{RES}/{key}_{a}.mp4" for a, _ in AUDIOS]
        ls = [f"{LS_DIR}/{key}_{a}.mp4" for a, _ in AUDIOS]
        orig = f"{IN}/{key}.mp4"
        rows = [[(orig, "원본")] + [(p, f"MuseTalk · {label}") for p, (_, label) in zip(mt, AUDIOS)],
                [(orig, "원본")] + [(p, f"LatentSync · {label}") for p, (_, label) in zip(ls, AUDIOS)]]
        passes = []
        for i, (a, label) in enumerate(AUDIOS, start=1):
            active = {(0, i), (1, i)} | ({(0, 0), (1, 0)} if a == "en_orig" else set())
            note = "  (원본 칸과 같은 소리)" if a == "en_orig" else ""
            passes.append((f"지금 소리: {label}{note}  →  노란 테두리 칸", f"{IN}/{key}_{a}.wav", active))
        n = min(lt.count_frames(p) for row in rows for p, _ in row)
        w, h = lt.video_size(orig)
        crop = lt.face_crop_box(coords(key), w, h)
        out = f"{OUT}/{name}_비교_MuseTalk_LatentSync.mp4"
        make_grid(rows, passes, crop, n, out, f"{WORK}/grid_{key}")
        print(f"{out}  ({n}프레임 x {len(passes)}번, {os.path.getsize(out) / 1e6:.1f}MB)", flush=True)


if __name__ == "__main__":
    for key in SEGMENTS:
        for a, _ in AUDIOS:
            for p in (f"{IN}/{key}_{a}.wav", f"{RES}/{key}_{a}.mp4"):
                assert os.path.exists(p), f"{p} 가 없습니다. 노트북을 먼저 끝까지 돌리세요."
    t0 = time.time()
    latentsync_all()
    compare_all()
    print(f"끝 {time.time() - t0:.0f}초")
