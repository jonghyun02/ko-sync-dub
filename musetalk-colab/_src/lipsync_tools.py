"""립싱크 비교 노트북에서 쓰는 함수 모음. 표준 라이브러리와 numpy, ffmpeg 만 쓴다.

TTS 가상환경(tts_env)과 Colab 기본 파이썬 양쪽에서 불러 쓴다.
"""
import os
import subprocess
import wave

import numpy as np


# ---------------------------------------------------------------- 음성 파일
def read_wav(path):
    """16비트 PCM wav 를 모노 float32 로 읽는다."""
    with wave.open(path, "rb") as w:
        sr, n, ch, width = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
        if width != 2:
            raise ValueError(f"{path}: 16비트 PCM 이 아닙니다 (샘플 폭 {width}바이트)")
        x = np.frombuffer(w.readframes(n), np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def write_wav(path, x, sr):
    """모노 float32 를 16비트 PCM wav 로 쓴다."""
    x = np.clip(np.asarray(x, np.float32), -1.0, 1.0)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes((x * 32767.0).astype(np.int16).tobytes())


def peak_normalize(x, peak_db=-1.0):
    m = float(np.abs(x).max()) if len(x) else 0.0
    return x if m < 1e-6 else x * (10 ** (peak_db / 20.0) / m)


def trim_silence(x, sr, top_db=40.0, frame_sec=0.02):
    """앞뒤 무음을 잘라낸다. 가장 큰 20ms 구간보다 top_db 이상 작은 구간을 무음으로 본다."""
    n = max(1, int(sr * frame_sec))
    k = len(x) // n
    if k == 0:
        return x
    rms = np.sqrt((x[: k * n].reshape(k, n) ** 2).mean(axis=1) + 1e-12)
    loud = np.where(20 * np.log10(rms / rms.max()) > -top_db)[0]
    if len(loud) == 0:
        return x
    a = max(0, (loud[0] - 1) * n)          # 앞뒤로 한 칸(20ms)씩 여유를 둔다
    b = min(len(x), (loud[-1] + 2) * n)
    return x[a:b]


def atempo(x, sr, factor, tmp_dir):
    """ffmpeg atempo 로 음높이는 두고 빠르기만 바꾼다. factor 2 = 두 배 빠르게."""
    if abs(factor - 1.0) < 1e-3:
        return x
    chain, f = [], float(factor)
    while f > 2.0:                          # 오래된 ffmpeg 은 atempo 한 번에 0.5~2.0 만 받는다
        chain.append(2.0)
        f /= 2.0
    while f < 0.5:
        chain.append(0.5)
        f /= 0.5
    chain.append(f)
    os.makedirs(tmp_dir, exist_ok=True)
    src, dst = os.path.join(tmp_dir, "_atempo_in.wav"), os.path.join(tmp_dir, "_atempo_out.wav")
    write_wav(src, x, sr)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src,
                    "-filter:a", ",".join(f"atempo={c:.6f}" for c in chain),
                    "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le", dst], check=True)
    y, _ = read_wav(dst)
    return y


def fit_track(clips, starts, slot_ends, total_sec, sr, tmp_dir):
    """큐마다 만든 음성을 큐 시작 시각에 놓아 total_sec 길이 트랙 하나로 만든다.

    음성이 자리(큐 시작 ~ 다음 큐 시작)보다 길면 자리에 맞게 빠르게 한다. 짧으면 그대로 두고 뒤는 무음.
    """
    out = np.zeros(int(round(total_sec * sr)), np.float32)
    rows = []
    for x, t0, t1 in zip(clips, starts, slot_ends):
        slot = max(0.05, t1 - t0)
        d = len(x) / sr
        speed = max(1.0, d / slot)
        y = atempo(x, sr, speed, tmp_dir) if speed > 1.0 else x
        i = int(round(max(0.0, t0) * sr))
        j = min(len(out), i + len(y))
        out[i:j] += y[: j - i]
        rows.append({"시작(초)": round(t0, 2), "자리(초)": round(slot, 2), "TTS 길이(초)": round(d, 2),
                     "빠르기(배)": round(speed, 2), "잘린 길이(초)": round(max(0, i + len(y) - len(out)) / sr, 2)})
    return out, rows


# ---------------------------------------------------------------- 영상
def count_frames(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                          "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout.strip()
    return int(out)


def video_size(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                          "-show_entries", "stream=width,height", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout.strip()
    w, h = out.split(",")[:2]
    return int(w), int(h)


def face_crop_box(coords, width, height, scale=1.3):
    """MuseTalk 얼굴 상자(프레임마다 x1,y1,x2,y2)를 모두 덮는 정사각형 자르기 상자 (크기, x, y)."""
    boxes = [b for b in coords if any(b)]
    if not boxes:
        s = min(width, height) // 2 * 2
        return s, (width - s) // 2 // 2 * 2, (height - s) // 2 // 2 * 2
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    s = min(max(x2 - x1, y2 - y1) * scale, width, height)
    s = int(s) // 2 * 2
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x = int(min(max(cx - s / 2, 0), width - s)) // 2 * 2
    y = int(min(max(cy - s / 2, 0), height - s)) // 2 * 2
    return s, x, y


def make_compare(panels, labels, passes, crop, n_frames, out_path, font, tmp_dir,
                 fps=25, panel=400, bar=46, foot=56):
    """얼굴 부분을 잘라 여러 칸을 나란히 놓은 비교 영상을 만든다.

    panels : 칸마다 영상 경로 (같은 해상도·같은 프레임 수)
    labels : 칸 위에 쓸 이름
    passes : [(아래 자막, 음성 경로, 노란 테두리를 칠 칸 번호 목록), ...]
             소리마다 한 바퀴씩 같은 화면을 다시 틀고, 그 소리로 만든 칸에 테두리를 친다.
    crop   : face_crop_box() 결과 (크기, x, y)
    """
    os.makedirs(tmp_dir, exist_ok=True)
    s, cx, cy = crop
    dur = n_frames / fps
    label_files = []
    for i, text in enumerate(labels):
        p = os.path.join(tmp_dir, f"label_{i}.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
        label_files.append(p)

    parts = []
    for k, (caption, audio, active) in enumerate(passes):
        cap_file = os.path.join(tmp_dir, f"caption_{k}.txt")
        with open(cap_file, "w", encoding="utf-8") as f:
            f.write(caption)
        graph = []
        for i in range(len(panels)):
            chain = (f"[{i}:v]trim=end_frame={n_frames},setpts=PTS-STARTPTS,"
                     f"crop={s}:{s}:{cx}:{cy},scale={panel}:{panel}:flags=lanczos,setsar=1,"
                     f"pad={panel}:{panel + bar}:0:{bar}:color=black,"
                     f"drawtext=fontfile={font}:textfile={label_files[i]}:fontcolor=white:fontsize=24:"
                     f"x=(w-text_w)/2:y=({bar}-text_h)/2")
            if i in active:
                chain += f",drawbox=x=0:y={bar}:w={panel}:h={panel}:color=yellow:t=6"
            graph.append(chain + f"[p{i}]")
        graph.append("".join(f"[p{i}]" for i in range(len(panels)))
                     + f"hstack=inputs={len(panels)},pad=iw:ih+{foot}:0:0:color=black,"
                     f"drawtext=fontfile={font}:textfile={cap_file}:fontcolor=yellow:fontsize=26:"
                     f"x=(w-text_w)/2:y=h-{foot}+({foot}-text_h)/2[v]")
        graph.append(f"[{len(panels)}:a]aresample=48000,apad,atrim=0:{dur:.4f},asetpts=PTS-STARTPTS[a]")
        part = os.path.join(tmp_dir, f"part_{k}.mp4")
        cmd = ["ffmpeg", "-y", "-v", "error"]
        for p in panels:
            cmd += ["-i", p]
        cmd += ["-i", audio, "-filter_complex", ";".join(graph), "-map", "[v]", "-map", "[a]",
                "-r", str(fps), "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "160k", "-ac", "1", "-ar", "48000", part]
        subprocess.run(cmd, check=True)
        parts.append(part)

    list_file = os.path.join(tmp_dir, "parts.txt")
    with open(list_file, "w", encoding="utf-8") as f:
        f.writelines(f"file '{p}'\n" for p in parts)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", list_file,
                    "-c", "copy", "-movflags", "+faststart", out_path], check=True)
    return out_path


def make_preview_webm(src, dst, width=960, crf=40):
    """VS Code 노트북 출력은 H.264(mp4)를 못 틀어서, 미리 보기용 WebM(VP9+Opus)을 따로 만든다.
    노트북 파일 안에 base64로 들어가므로 작게 만든다. 제대로 보려면 mp4를 받아서 본다."""
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-vf", f"scale={width}:-2",
                    "-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8", "-row-mt", "1",
                    "-crf", str(crf), "-b:v", "0", "-c:a", "libopus", "-b:a", "64k", dst], check=True)
    return dst
