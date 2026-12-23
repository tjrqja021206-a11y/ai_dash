"""추적 결과를 다루는 함수 시험 (모델 없이 빠르게)"""

import numpy as np
import pytest

from services.overlay import _lookup
from services.pose_pipeline import PosePipeline, TrackData, resample_track


def track(frames, fps=60.0):
    """왼쪽에서 오른쪽으로 일정하게 걷는 사람"""
    data = TrackData(1)
    for f in frames:
        data.frame_indices.append(f)
        data.times.append(f / fps)
        data.keypoints.append(np.full((17, 2), 100.0 + f, np.float32))
        data.confidences.append(0.9)
    return data


@pytest.mark.parametrize("video_fps, stride", [(60, 3), (30, 2), (25, 1), (20, 1), (15, 1), (240, 12)])
def test_frames_to_skip(video_fps, stride):
    pipeline = object.__new__(PosePipeline)
    pipeline.project = {"max_process_fps": 20}
    assert pipeline.frame_stride(video_fps) == stride


def test_skipped_frames_are_filled_in_time():
    """3장에 1장만 봐도 학습 때와 같은 간격의 좌표가 만들어져야 함"""
    every = resample_track(track(range(0, 121)), 59.88, 0.25)
    third = resample_track(track(range(0, 121, 3)), 59.88, 0.25)
    np.testing.assert_allclose(every.to_numpy(), third.to_numpy(), atol=0.01)


def test_hidden_moment_is_left_out():
    """0.25초보다 오래 가려진 구간은 지어내지 않고 비워 둠"""
    frames = [*range(0, 31), *range(61, 91)]
    result = resample_track(track(frames), 60.0, 0.25)
    assert result.iloc[35:55].isna().all().all()
    assert result.iloc[:30].notna().all().all()


def test_overlay_moves_smoothly_between_detections():
    table = _lookup(track([0, 3, 6]), max_back=3)
    assert [table[i][0, 0] for i in range(7)] == [100, 101, 102, 103, 104, 105, 106]


def test_overlay_does_not_connect_missing_joints():
    """못 찾은 관절은 (0, 0)이므로, 그쪽으로 선이 빨려 가지 않아야 함"""
    data = track([0, 3])
    data.keypoints[1][9] = 0
    assert _lookup(data, max_back=3)[1][9, 0] == 100


def test_overlay_stops_when_the_person_disappears():
    table = _lookup(track([0, 30]), max_back=3)
    assert 3 in table and 4 not in table and 30 in table
