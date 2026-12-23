"""관절 좌표에서 특징을 계산하는 함수 시험"""

import numpy as np
import pandas as pd
import pytest

from src.feature_utils import (
    calculate_angle,
    flip_keypoints_horizontal,
    normalize_by_shoulder_width,
)
from src.pose_utils import COCO_KEYPOINT_NAMES
from src.realtime_utils import PredictionStabilizer
from src.sequence_utils import resample_sequence

ROOT_CLIP = "data/motion_capture_keypoints/S01/S01_A003_T01.csv"
LEFT_RIGHT = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]


@pytest.fixture
def body():
    """서로 다른 위치에 있는 관절 17개"""
    return np.random.default_rng(0).uniform(100, 500, size=(17, 2)).astype(np.float32)


@pytest.fixture(scope="module")
def clip(motion):
    path = motion.ROOT / ROOT_CLIP
    return pd.read_csv(path).sort_values("frame_id").reset_index(drop=True)


def columns(axis):
    return [f"{name}_{axis}_px" for name in COCO_KEYPOINT_NAMES]


# ---------- 각도와 정규화 ----------
@pytest.mark.parametrize(
    "end, expected",
    [((1, 0), 0), ((0, 1), 90), ((-1, 0), 180)],
)
def test_angle_of_known_points(end, expected):
    assert calculate_angle((1, 0), (0, 0), end) == pytest.approx(expected, abs=0.1)


def test_normalize_ignores_position_and_size(body):
    """카메라와의 거리나 화면 속 위치가 달라도 같은 자세는 같은 값이어야 한다."""
    near = normalize_by_shoulder_width(body)[0]
    far = normalize_by_shoulder_width(body * 0.4 + 70)[0]
    np.testing.assert_allclose(near, far, atol=1e-3)


def test_flip_swaps_left_and_right(body):
    flipped = flip_keypoints_horizontal(body)
    for left, right in LEFT_RIGHT:
        np.testing.assert_allclose(flipped[left], body[right] * [-1, 1])
    np.testing.assert_allclose(flip_keypoints_horizontal(flipped), body)


# ---------- 시간 맞추기 ----------
def test_resample_fills_missing_frames():
    """프레임이 빠져 있어도 시간에 맞춰 같은 간격으로 채운다."""
    ids = np.array([0, 1, 2, 7, 10])
    result = resample_sequence(ids[:, None] * 2.0, ids, target_steps=11)
    np.testing.assert_allclose(result[:, 0], np.arange(11) * 2.0, atol=1e-4)


@pytest.mark.parametrize("ids", [[0], [5, 5]])
def test_resample_rejects_unusable_input(ids):
    with pytest.raises(ValueError):
        resample_sequence(np.ones((len(ids), 3)), ids)


# ---------- 방향에 덜 민감한 특징 ----------
def test_features_are_same_when_mirrored(motion, clip):
    """왼손잡이가 해도, 거울처럼 뒤집혀도 같은 동작으로 봐야 한다."""
    mirrored = clip.copy()
    for left, right in LEFT_RIGHT:
        for axis in "xy":
            a, b = columns(axis)[left], columns(axis)[right]
            mirrored[[a, b]] = clip[[b, a]].to_numpy()
    mirrored[columns("x")] = 1920 - mirrored[columns("x")]

    for make in (motion.robust_frame_features, motion.extended_frame_features):
        np.testing.assert_allclose(make(clip), make(mirrored), atol=1e-5)


def test_extended_features_ignore_size(motion, clip):
    scaled = clip.copy()
    scaled[columns("x") + columns("y")] *= 0.5
    np.testing.assert_allclose(
        motion.extended_frame_features(clip),
        motion.extended_frame_features(scaled),
        atol=1e-4,
    )


def test_two_second_windows(motion):
    ranges = list(motion.window_ranges(180, 60, 2.0, 0.25))
    assert ranges[0] == (0, 120)
    assert ranges[1] == (15, 135)
    assert ranges[-1] == (60, 180)


# ---------- 실시간 화면의 흔들림 방지 ----------
def test_label_is_shown_only_after_enough_votes():
    stabilizer = PredictionStabilizer(buffer_size=5, min_votes=3)
    shown = [stabilizer.update(x) for x in ["push", "push", "kick", "push"]]
    assert shown == ["UNKNOWN", "UNKNOWN", "UNKNOWN", "push"]
