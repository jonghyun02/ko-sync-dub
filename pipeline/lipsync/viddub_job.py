"""Optional VidDub single-speaker stage for a completed ko-sync-dub mix.

Run with the server Python. Use --prepare-only to render separately on Colab
or --rendered to finish an already rendered lip-sync video. All output goes
to a separate run directory. The original job and server state are read-only.
"""
import argparse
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


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def probe(path):
    args = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
            'stream=width,height,nb_frames,avg_frame_rate', '-of', 'json', str(path)]
    stream, = json.loads(subprocess.check_output(args))['streams']
    if stream['avg_frame_rate'] != '25/1':
        raise ValueError(f'Expected a 25 fps stream at {path}')
    return stream['width'], stream['height'], int(stream['nb_frames'])


def prepare(job, out):
    import soundfile as sf

    work = job / 'work'
    st = json.loads((job / 'state.json').read_text(encoding='utf-8'))
    source = Path(st['input_video'])
    mix = Path(st['final_mix_wav'])
    if out.is_relative_to(job):
        raise ValueError('Choose an output directory separate from the server job')
    stage = out / 'work'
    stage.mkdir(parents=True, exist_ok=True)
    # Reuse the current worker's stem or its legacy per-segment fallback.
    stem = Path(st.get('dub_vocals_wav') or work / 's5_post_mix/dub_vocals.wav')
    if stem.is_file() and stem.stat().st_size > 44:
        st['dub_vocals_wav'] = str(stem)
    else:
        (stage / 's5_post_mix').mkdir(exist_ok=True)
        shutil.copyfile(work / 'manifest_mix.json', stage / 'manifest_mix.json')
        for seg in worker.load_manifest(work, 'mix'):
            fn = f"seg_{int(seg['segment_id']):04d}_synced.wav"
            shutil.copyfile(work / 's5_post_mix' / fn, stage / 's5_post_mix' / fn)
    vocals = worker.build_dub_vocals(stage, st)
    cache = work / 's6_lipsync/face_cache'
    done = cache / 'done.json'
    meta = json.loads(done.read_text(encoding='utf-8')) if done.is_file() else {}
    video = cache / 'video25.mp4'
    if not (video.is_file() and meta.get('video_size') == source.stat().st_size
            and meta.get('video_mtime_ns') == source.stat().st_mtime_ns
            and meta.get('video25_bytes') == video.stat().st_size
            and not meta.get('start') and not meta.get('duration')):
        video = stage / 'video25.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-y', '-i', str(source),
                        '-an', '-r', '25', '-c:v', 'libx264', '-crf', '16',
                        '-pix_fmt', 'yuv420p', str(video)], check=True)
    width, height, count = probe(video)
    target = round(sf.info(mix).duration * 25)
    if abs(sf.info(vocals).duration - sf.info(mix).duration) > .04:
        raise ValueError('Vocal and mix timelines differ by more than one frame')
    if abs(count - target) > 3:
        raise ValueError('Video and mix have incompatible durations')
    record = dict(video=str(video), vocals=str(vocals), mix=str(mix), width=width,
                  height=height, frames=min(target,count), video_frames=count,
                  sha256={p.name:sha256(p) for p in (video,vocals,mix)})
    (out / 'inputs.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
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
    protect.add_argument('--protect-chin',action='store_true',
                         help='Keep the original chin outline when two jaw lines overlap')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--prepare-only',action='store_true')
    group.add_argument('--rendered',type=Path)
    args=p.parse_args()
    if args.keep_jaw and (args.protect_jaw or args.protect_profile or args.protect_chin or args.rendered):
        p.error('--keep-jaw applies to shot-based local generation only')
    out=args.out_dir.resolve()
    if (out / worker.result_name(True)).exists():
        p.error('Output exists. Choose a new directory.')
    info=prepare(args.job.resolve(),out)
    if args.prepare_only:
        print(json.dumps(info,indent=2))
        return
    raw=args.rendered
    root=args.viddub_root.resolve()
    exe=args.viddub_python or root/('.venv/Scripts/python.exe' if os.name=='nt' else '.venv/bin/python')
    if raw and probe(raw)!=(info['width'],info['height'],info['frames']):
        raise ValueError('Input render does not match the worker timeline')
    if args.protect_jaw or args.protect_profile or args.protect_chin:
        protected=out/'protected.mp4'
        subprocess.run([str(exe),str(Path(__file__).with_name('viddub_protect.py')),
                        '--root',str(root),'--inputs',str(out/'inputs.json'),
                        '--out',str(protected),
                        *(['--protect-profile'] if args.protect_profile else []),
                        *(['--protect-chin'] if args.protect_chin else []),
                        *(['--rendered',str(raw)] if raw else [])],check=True)
        raw=protected
    elif raw is None:
        raw=out/'lipsync_raw.mp4'
        subprocess.run([str(exe), str(root/'scripts/infer_shots.py'),
                        '--video',info['video'],'--audio',info['vocals'],
                        '--frames',str(info['frames']),'--single-speaker','--out',str(raw),
                        *(['--keep-jaw'] if args.keep_jaw else [])],
                       check=True)
    if probe(raw)!=(info['width'],info['height'],info['frames']):
        raise ValueError('Rendered frames do not match the worker timeline')
    name=worker.stage_finish(out,dict(lipsync_video=str(raw), final_mix_wav=info['mix']),True)
    print(out/name)


if __name__=='__main__':
    main()
