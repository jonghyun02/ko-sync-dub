"""Single-speaker VidDub compositing via --protect-jaw or --protect-profile."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def generate(weights, info, output):
    """Mirror the unsegmented VidDub baseline while respecting the mix duration."""
    from scripts import infer, infer_shots

    runtime = infer.load_inference_runtime(weights / 'VidDub', weights)
    reader = infer.decord.VideoReader(info['video'], num_threads=2)
    source = infer_shots.Shot(reader, 0, info['frames'])
    audio = infer.librosa.load(info['vocals'], sr=16000, mono=True)[0]
    length = info['frames'] * 640
    audio = np.pad(audio[:length], (0, max(0, length-len(audio))))
    with infer.Mp4StreamWriter(output, source.width, source.height, audio=audio, fps=25) as writer:
        infer.dub_video_stream(
            runtime['models'], source, audio, writer, steps=runtime['steps'],
            audio_cfg=runtime['audio_cfg'], sample_fn=runtime['sample_fn'],
            fps=25, mode='auto', overlap=17, composite_mask='box', harmonize=True,
        )


def protect(info, rendered, output, *, keep_profile=False):
    from data.s01_analyze import detect_landmarks_iter
    from viddub.full_context.shot_composite import paste_mouth
    try:
        from viddub.full_context.inference import clean_landmark_track
    except ImportError:
        clean_landmark_track = None

    width, height, n = int(info['width']), int(info['height']), int(info['frames'])
    if width % 2 != 0 or height % 2 != 0:
        raise ValueError(f'yuv420p requires even dimensions (got {width}x{height})')

    def frames(path):
        video = cv2.VideoCapture(str(path))
        try:
            if not video.isOpened() or abs(video.get(cv2.CAP_PROP_FPS)-25) > .001:
                raise ValueError(f'Expected 25 fps video at {path}')
            for i in range(n):
                ok, frame = video.read()
                if not ok or frame.shape != (height, width, 3):
                    raise ValueError(f'Invalid frame {i} at {path}')
                yield frame
        finally:
            video.release()

    track = (cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)[None] for frame in frames(info['video']))
    landmarks, _ = detect_landmarks_iter(track, n, height, width)
    if clean_landmark_track is not None:
        landmarks = clean_landmark_track(landmarks, height, width)
    valid = np.isfinite(landmarks).all(axis=(1, 2))
    print(f'Face tracked in {valid.sum()}/{n} frames')
    if not valid.any():
        raise ValueError('No face track available for compositing')

    # The worker supplies the final audio. Stream only video to the encoder (atomic output).
    tmp_out = output.with_name(f'.{output.name}.{os.getpid()}.tmp.mp4')
    cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-y', '-f', 'rawvideo',
           '-pix_fmt', 'bgr24', '-s', f'{width}x{height}', '-r', '25', '-i', '-',
           '-c:v', 'libx264', '-threads', '4', '-preset', 'fast', '-crf', '15',
           '-pix_fmt', 'yuv420p', str(tmp_out)]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            options = {'keep_profile': True} if keep_profile else {'keep_jaw': True}
            for src, gen, lm in zip(frames(info['video']), frames(rendered), landmarks, strict=True):
                enc.stdin.write(paste_mouth(src, gen, lm, **options).tobytes())
        if enc.returncode:
            raise subprocess.CalledProcessError(enc.returncode, cmd)
        os.replace(tmp_out, output)
    except BaseException:
        tmp_out.unlink(missing_ok=True)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--weight-root', type=Path, help='Defaults to weights/ inside --root')
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--rendered', type=Path)
    p.add_argument('--protect-profile', action='store_true')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.root.resolve()))
    cv2.setNumThreads(1)
    info = json.loads(args.inputs.read_text(encoding='utf-8'))
    raw = args.rendered or args.out.with_name('base.mp4')
    if args.out.exists() or (args.rendered is None and raw.exists()):
        p.error('Choose an empty run directory')
    if args.rendered is None:
        generate(args.weight_root or args.root / 'weights', info, raw)
    protect(info, raw, args.out, keep_profile=args.protect_profile)


if __name__ == '__main__':
    main()
