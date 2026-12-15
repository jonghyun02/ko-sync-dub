"""Optional VidDub single-speaker stage for a completed ko-sync-dub mix.

Run with the server Python. Use --prepare-only to render separately on Colab
or --rendered to finish an already rendered lip-sync video. All output goes
to a separate run directory. The original job and server state are read-only.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'server'), str(ROOT)]
import worker

_STRIP_ENV_KEYS = (
    'ANTHROPIC_API_KEY', 'GEMINI_API_KEY', 'OPENAI_API_KEY',
    'LANGSMITH_API_KEY', 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN',
    'VIRTUAL_ENV', 'CONDA_PREFIX', 'CONDA_DEFAULT_ENV', 'PYTHONPATH',
)


def _clean_env():
    env = dict(os.environ)
    strip_prefixes = ['/opt/conda/envs/']
    for k in ('VIRTUAL_ENV', 'CONDA_PREFIX'):
        v = (env.get(k) or '').strip()
        if v:
            strip_prefixes.append(v)
            try:
                rp = os.path.realpath(v)
                if rp and rp != v:
                    strip_prefixes.append(rp)
            except OSError:
                pass
    for k in _STRIP_ENV_KEYS:
        env.pop(k, None)
    ld = env.get('LD_LIBRARY_PATH')
    if ld and os.name != 'nt':
        norm_prefixes = tuple(p.rstrip('/') + '/' for p in strip_prefixes if p)
        kept = []
        for entry in ld.split(':'):
            if not entry:
                continue
            ep = entry.rstrip('/') + '/'
            if any(ep.startswith(pref) for pref in norm_prefixes):
                continue
            kept.append(entry)
        if kept:
            env['LD_LIBRARY_PATH'] = ':'.join(kept)
        else:
            env.pop('LD_LIBRARY_PATH', None)
    return env


def _resolve_job_file(raw, *fallbacks):
    if raw:
        p = Path(raw)
        if p.is_file():
            return p
    for fb in fallbacks:
        if fb.is_file():
            return fb
    raise FileNotFoundError(f'Required file not found: {raw or (fallbacks[0] if fallbacks else "")}')


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def probe(path):
    args = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
            'stream=width,height,nb_frames,avg_frame_rate', '-of', 'json', str(path)]
    streams = json.loads(subprocess.check_output(args, env=_clean_env())).get('streams') or []
    if not streams:
        raise ValueError(f'No video stream found at {path}')
    stream = streams[0]
    raw_fps = str(stream.get('avg_frame_rate') or '0/1')
    try:
        fps = Fraction(raw_fps)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f'Invalid frame rate {raw_fps!r} at {path}') from exc
    if abs(float(fps) - 25.0) > 0.01:
        raise ValueError(f'Expected a 25 fps stream at {path} (got {raw_fps})')
    nb_raw = stream.get('nb_frames')
    if nb_raw is not None and str(nb_raw).isdigit():
        count = int(nb_raw)
    else:
        pkt_args = ['ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v:0',
                    '-show_entries', 'stream=nb_read_packets', '-of', 'json', str(path)]
        pkt_streams = json.loads(subprocess.check_output(pkt_args, env=_clean_env())).get('streams') or []
        nb_pkt = pkt_streams[0].get('nb_read_packets') if pkt_streams else None
        if not nb_pkt or not str(nb_pkt).isdigit():
            raise ValueError(f'Could not determine frame count at {path}')
        count = int(nb_pkt)
    return int(stream['width']), int(stream['height']), count


def prepare(job, out):
    import soundfile as sf

    work = job / 'work'
    st = json.loads((job / 'state.json').read_text(encoding='utf-8'))
    source = _resolve_job_file(
        st.get('input_video'),
        work / 'input' / 'source.mp4',
        work / 's0_media' / 'video_only.mp4',
    )
    mix = _resolve_job_file(st.get('final_mix_wav'), work / 's5_post_mix' / 'final_mixed_master.wav')
    if out.is_relative_to(job) or job.is_relative_to(out):
        raise ValueError('Choose an output directory separate from the server job')
    stage = out / 'work'
    stage.mkdir(parents=True, exist_ok=True)
    # Reuse the current worker's stem or its legacy per-segment fallback.
    stem_raw = st.get('dub_vocals_wav')
    stem = Path(stem_raw) if stem_raw and Path(stem_raw).is_file() else (work / 's5_post_mix' / 'dub_vocals.wav')
    if stem.is_file() and stem.stat().st_size > 44:
        st['dub_vocals_wav'] = str(stem)
    else:
        st.pop('dub_vocals_wav', None)
        st['bgm_wav'] = str(_resolve_job_file(st.get('bgm_wav'), work / 's1_preprocess' / 'roformer' / 'no_vocals.wav'))
        (stage / 's5_post_mix').mkdir(exist_ok=True)
        shutil.copyfile(work / 'manifest_mix.json', stage / 'manifest_mix.json')
        for seg in worker.load_manifest(work, 'mix'):
            fn = f"seg_{int(seg['segment_id']):04d}_synced.wav"
            shutil.copyfile(work / 's5_post_mix' / fn, stage / 's5_post_mix' / fn)
    vocals = worker.build_dub_vocals(stage, st)
    cache = work / 's6_lipsync/face_cache'
    done = cache / 'done.json'
    meta = {}
    if done.is_file():
        try:
            meta = json.loads(done.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            meta = {}
    cached_video = cache / 'video25.mp4'
    video = stage / 'video25.mp4'
    src_stat = source.stat()
    meta_video = str(meta.get('video') or '')
    same_video = (
        not meta_video
        or os.path.normcase(meta_video) == os.path.normcase(str(source.resolve()))
    )
    if (
        cached_video.is_file()
        and same_video
        and meta.get('video_size') == src_stat.st_size
        and meta.get('video_mtime_ns') == src_stat.st_mtime_ns
        and meta.get('video25_bytes') == cached_video.stat().st_size
        and not meta.get('start')
        and not meta.get('duration')
    ):
        shutil.copyfile(cached_video, video)
    else:
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-y', '-i', str(source),
                        '-an', '-r', '25', '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
                        '-c:v', 'libx264', '-crf', '16',
                        '-pix_fmt', 'yuv420p', str(video)], check=True, env=_clean_env())
    width, height, count = probe(video)
    target = round(sf.info(mix).duration * 25)
    if abs(sf.info(vocals).duration - sf.info(mix).duration) > .04:
        raise ValueError('Vocal and mix timelines differ by more than one frame')
    if abs(count - target) > 3:
        raise ValueError('Video and mix have incompatible durations')
    record = dict(video=str(video), vocals=str(vocals), mix=str(mix), width=width,
                  height=height, frames=min(target,count), video_frames=count,
                  sha256={p.name:sha256(p) for p in (video,vocals,mix)})
    inputs_path = out / 'inputs.json'
    tmp_inputs = inputs_path.with_name(f'.{inputs_path.name}.{os.getpid()}.tmp')
    try:
        tmp_inputs.write_text(json.dumps(record, indent=2), encoding='utf-8')
        os.replace(tmp_inputs, inputs_path)
    except BaseException:
        tmp_inputs.unlink(missing_ok=True)
        raise
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job',required=True,type=Path)
    p.add_argument('--out-dir',required=True,type=Path)
    p.add_argument('--viddub-root',type=Path,default=ROOT.parent/'VidDub')
    p.add_argument('--viddub-python',type=Path)
    p.add_argument('--keep-jaw',action='store_true',
                   help='Keep generated jaw motion in local shot-by-shot inference')
    protect=p.add_mutually_exclusive_group()
    protect.add_argument('--protect-jaw',action='store_true',
                         help='Use one VidDub render and limit edits near the jaw before the final mix')
    protect.add_argument('--protect-profile',action='store_true',
                         help='Use jaw protection and retain visible lips during large head turns')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--prepare-only',action='store_true')
    group.add_argument('--rendered',type=Path)
    args=p.parse_args()
    if args.keep_jaw and (args.protect_jaw or args.protect_profile or args.rendered):
        p.error('--keep-jaw applies to shot-based local generation only')
    out=args.out_dir.resolve()
    job=args.job.resolve()
    if out.is_relative_to(job) or job.is_relative_to(out):
        p.error('Choose an output directory separate from the server job')
    if (out / worker.result_name(True)).exists():
        p.error('Output exists. Choose a new directory.')
    raw=args.rendered
    root=args.viddub_root.resolve()
    exe=args.viddub_python or root/('.venv/Scripts/python.exe' if os.name=='nt' else '.venv/bin/python')
    if raw is not None and not raw.is_file():
        p.error(f'Rendered video not found: {raw}')
    needs_viddub = not args.prepare_only and (args.protect_jaw or args.protect_profile or raw is None)
    if needs_viddub and not exe.is_file():
        p.error(f'VidDub Python executable not found: {exe}')
    shot_mode = not args.prepare_only and not (args.protect_jaw or args.protect_profile) and raw is None
    if shot_mode and not (root / 'scripts' / 'infer_shots.py').is_file():
        p.error(f'VidDub shot inference script not found: {root / "scripts" / "infer_shots.py"}')
    if not args.prepare_only and (args.protect_jaw or args.protect_profile):
        if (out / 'protected.mp4').exists() or (raw is None and (out / 'base.mp4').exists()):
            p.error('Choose an empty run directory')
    info=prepare(job,out)
    if args.prepare_only:
        print(json.dumps(info,indent=2))
        return
    if raw:
        rw, rh, rf = probe(raw)
        if args.protect_jaw or args.protect_profile:
            valid_frames = info['frames'] <= rf <= info['video_frames']
        else:
            valid_frames = rf == info['frames']
        if (rw, rh) != (info['width'], info['height']) or not valid_frames:
            raise ValueError('Input render does not match the worker timeline')
    sub_env = _clean_env()
    if args.protect_jaw or args.protect_profile:
        protected=out/'protected.mp4'
        subprocess.run([str(exe),str(Path(__file__).with_name('viddub_protect.py')),
                        '--root',str(root),'--inputs',str(out/'inputs.json'),
                        '--out',str(protected),
                        *(['--protect-profile'] if args.protect_profile else []),
                        *(['--rendered',str(raw)] if raw else [])],check=True,env=sub_env)
        raw=protected
    elif raw is None:
        raw=out/'lipsync_raw.mp4'
        subprocess.run([str(exe), str(root/'scripts/infer_shots.py'),
                        '--video',info['video'],'--audio',info['vocals'],
                        '--frames',str(info['frames']),'--single-speaker','--out',str(raw),
                        *(['--keep-jaw'] if args.keep_jaw else [])],
                       check=True,env=sub_env)
    if probe(raw)!=(info['width'],info['height'],info['frames']):
        raise ValueError('Rendered frames do not match the worker timeline')
    name=worker.stage_finish(out,dict(lipsync_video=str(raw), final_mix_wav=info['mix']),True)
    print(out/name)


if __name__=='__main__':
    main()
