import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
class VidDubJobTest(unittest.TestCase):
    def test_chin_requires_a_single_protection_mode(self):
        command = [sys.executable, str(ROOT / "pipeline/lipsync/viddub_job.py")]
        help_text = subprocess.check_output([*command, "--help"], text=True)
        self.assertIn("--protect-chin", help_text)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            for flag in ("--protect-profile", "--protect-jaw", "--keep-jaw"):
                with self.subTest(flag=flag):
                    result = subprocess.run(
                        [*command, "--job", tmp, "--out-dir", str(out), "--protect-chin", flag],
                        capture_output=True, text=True,
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(flag, result.stderr)
                    self.assertFalse(out.exists())

    def test_reuse_render_and_mux_without_changing_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            job = base / "job"
            stem = job / "work/s5_post_mix/dub_vocals.wav"
            stem.parent.mkdir(parents=True)
            video, mix = job / "source.mp4", job / "mix.wav"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=128x96:r=25:d=1",
                "-f", "lavfi", "-i", "sine=duration=1:sample_rate=48000",
                "-map", "0:v", str(video), "-map", "1:a", str(mix)
            ], check=True)
            shutil.copyfile(mix, stem)
            (job / "state.json").write_text(json.dumps(dict(input_video=str(video),
                                                           final_mix_wav=str(mix))))
            before = {p: p.read_bytes() for p in job.rglob("*") if p.is_file()}
            out = base / "run"
            subprocess.run([sys.executable, str(ROOT / "pipeline/lipsync/viddub_job.py"),
                            "--job", str(job), "--out-dir", str(out), "--rendered", str(video)],
                           check=True)
            self.assertEqual(before, {p: p.read_bytes() for p in job.rglob("*") if p.is_file()})
            result, = out.glob("*.mp4")
            streams = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(result)
            ]))["streams"]
            self.assertEqual({s["codec_type"] for s in streams}, {"video", "audio"})
            self.assertEqual(next(s["nb_frames"] for s in streams if s["codec_type"] == "video"), "25")


if __name__ == "__main__":
    unittest.main()
