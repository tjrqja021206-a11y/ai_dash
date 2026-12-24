"""여러 영상을 동시에 분석해도 하나씩 분석한 것과 결과가 같은지 확인"""

import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from services.model_loader import load_bundle
from services.pose_pipeline import PosePipeline, read_video_meta


@pytest.fixture(scope="module")
def pipeline():
    bundle = load_bundle()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("POSE_WORKERS", "2")
        return PosePipeline(bundle.pose_model_path, bundle.tracker_path, bundle.project)


@pytest.fixture(scope="module")
def mirrored(videos, tmp_path_factory):
    """같은 사람들이 좌우로 뒤집혀 나오는 영상. 두 영상의 결과가 섞이면 바로 드러남"""
    path = tmp_path_factory.mktemp("videos") / "mirrored.mp4"
    source = cv2.VideoCapture(str(videos["people"]))
    size = tuple(int(source.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), source.get(cv2.CAP_PROP_FPS), size)
    while (read := source.read())[0]:
        writer.write(cv2.flip(read[1], 1))
    writer.release()
    return path


def test_two_videos_at_once_give_the_same_result(pipeline, videos, mirrored, monkeypatch):
    paths = [videos["people"], mirrored]
    alone = [pipeline.extract_tracks(p, read_video_meta(p)) for p in paths]

    both_started = threading.Barrier(2, timeout=60)      # 두 영상이 정말 동시에 처리되지 않으면 실패
    track_frames = pipeline._track_frames

    def wait_for_the_other(*args):
        both_started.wait()
        return track_frames(*args)

    monkeypatch.setattr(pipeline, "_track_frames", wait_for_the_other)
    with ThreadPoolExecutor(2) as pool:
        together = list(pool.map(lambda p: pipeline.extract_tracks(p, read_video_meta(p)), paths))

    for (tracks, frames), (expected, expected_frames) in zip(together, alone):
        assert frames == expected_frames
        assert sorted(tracks) == sorted(expected) and len(tracks) >= 3
        for track_id, track in tracks.items():
            assert track.frame_indices == expected[track_id].frame_indices
            np.testing.assert_allclose(track.keypoints, expected[track_id].keypoints, atol=1e-2)


def test_model_is_returned_after_an_error(pipeline, videos, monkeypatch):
    def broken(*_):
        raise RuntimeError("분석 중 오류")

    monkeypatch.setattr(pipeline, "_track_frames", broken)
    for _ in range(3):                                   # 모델을 돌려주지 않으면 세 번째에서 멈춤
        with pytest.raises(RuntimeError):
            pipeline.extract_tracks(videos["people"], read_video_meta(videos["people"]))
    assert pipeline._models.qsize() == 2
