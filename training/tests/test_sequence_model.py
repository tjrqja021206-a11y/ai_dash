"""딥러닝(TCN) 비교 실험의 전처리 시험"""

import numpy as np

from src.tcn_input import LENGTH, sequence


def track(seconds=3.0, fps=30.0, seed=0):
    rng = np.random.default_rng(seed)
    times = np.arange(int(seconds * fps)) / fps
    pose = rng.uniform(100, 300, (1, 17, 2))
    return times, pose + 20 * np.sin(times)[:, None, None]


def test_position_and_height_do_not_matter():
    times, points = track()
    a, _ = sequence(times, points)
    b, _ = sequence(times, points * 1.7 + 250)
    np.testing.assert_allclose(a, b, atol=1e-3)


def test_same_shape_for_any_length_and_fps():
    for seconds, fps in ((1.0, 15), (3.0, 60), (20.0, 30)):
        x, mask = sequence(*track(seconds, fps))
        assert x.shape == (68, LENGTH) and np.isfinite(x).all()
        assert mask.sum() == min(LENGTH, len(np.arange(0, (int(seconds * fps) - 1) / fps + 1e-9, 1 / 15)))


def test_missing_joints_are_filled():
    times, points = track()
    points[10:20, 9] = 0                      # YOLO가 손목을 잠깐 놓침
    points[:, 3] = 0                          # 한 번도 보이지 않은 귀
    x, _ = sequence(times, points)
    assert np.isfinite(x).all()
