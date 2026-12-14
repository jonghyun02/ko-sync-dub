"""S1: shot boundaries via PySceneDetect AdaptiveDetector (optional stage)."""
from .ingest import probe_media
from .units import to_ms


def shots_from_scene_list(scene_list_ms, duration_ms: int):
    """scene_list_ms: [(start_ms, end_ms), ...]. Returns (shots, scene_cuts_ms) where
    scene_cuts_ms are the shot start times (first is always 0)."""
    if not scene_list_ms:
        return [{"scene_idx": 0, "start_ms": 0, "end_ms": duration_ms}], [0]
    starts = [0] + [s for s, _ in scene_list_ms[1:]]
    ends = [e for _, e in scene_list_ms[:-1]] + [duration_ms]
    shots = [{"scene_idx": i, "start_ms": s, "end_ms": e} for i, (s, e) in enumerate(zip(starts, ends))]
    return shots, starts


def detect_scenes(video_path, cfg: dict, duration_ms: int) -> dict:
    from scenedetect import AdaptiveDetector, detect  # lazy: optional dependency

    sc = cfg["scene"]
    fps = probe_media(video_path)["fps"]
    detector = AdaptiveDetector(
        adaptive_threshold=sc["adaptive_threshold"],
        window_width=sc["window_width"],
        min_scene_len=max(1, round(sc["min_scene_len_sec"] * fps)),  # frames in scenedetect 0.6.x
    )
    raw = detect(str(video_path), detector)
    scene_ms = [(to_ms(s.get_seconds()), to_ms(e.get_seconds())) for s, e in raw]
    shots, cuts = shots_from_scene_list(scene_ms, duration_ms)
    return {"shots": shots, "scene_cuts_ms": cuts, "backend": "scenedetect.AdaptiveDetector"}
