"""프레임을 묶어서 보내도 한 장씩 보낸 것과 결과가 같은지 확인 (GPU에서는 8장씩 묶어 보냄)"""

import numpy as np
import pytest

from services.model_loader import load_bundle
from services.pose_pipeline import GPU_BATCH, PosePipeline, read_video_meta


@pytest.fixture(scope="module")
def pipeline():
    bundle = load_bundle()
    return PosePipeline(bundle.pose_model_path, bundle.tracker_path, bundle.project)


def test_batch_gives_the_same_people_and_keypoints(pipeline, videos, monkeypatch):
    path = videos["people"]                              # 45장: 8로 나누어떨어지지 않아 마지막 묶음은 5장
    results = {}
    for batch in (1, GPU_BATCH):
        monkeypatch.setattr(pipeline, "batch", batch)
        results[batch] = pipeline.extract_tracks(path, read_video_meta(path))

    (one, frames), (many, many_frames) = results[1], results[GPU_BATCH]
    assert frames == many_frames == 45
    assert sorted(one) == sorted(many) and len(one) >= 3
    for track_id, track in one.items():
        assert track.frame_indices == many[track_id].frame_indices
        np.testing.assert_allclose(track.keypoints, many[track_id].keypoints, atol=0.5)      # 화면 픽셀
