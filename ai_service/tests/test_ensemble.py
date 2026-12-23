"""팀 앙상블 모델 시험: 웹 서비스에 연결해도 원래 계산과 답이 같고, 응답 형식이 기본 모델과 같은지"""

import pytest

from main import create_service
from services import ensemble_model
from services.model_loader import load_bundle


@pytest.fixture(scope="module")
def service():
    return create_service(load_bundle(), "ensemble")


@pytest.fixture(scope="module")
def result(service, videos, tmp_path_factory):
    """느린 모델이라 한 번만 분석해 여러 시험에서 같이 씀"""
    folder = tmp_path_factory.mktemp("overlay")
    return service.analyze_video(videos["people"], folder), folder


def test_answer_is_same_as_original(result, videos):
    original = ensemble_model.predict_video(videos["people"])["predictions"]
    ours = result[0]["predictions"]
    assert original
    assert [(p["track_id"], p["action_id"], p["confidence"], p["uncertain"]) for p in original] == \
           [(p["track_id"], p["action_id"], p["confidence"], p["is_uncertain"]) for p in ours]


def test_response_has_same_fields_as_default(result, client, videos):
    default = client.app.state.service.analyze_video(videos["people"])
    ours = result[0]
    assert ours.keys() == default.keys()
    assert ours["predictions"][0].keys() == default["predictions"][0].keys()


def test_overlay_is_made(result):
    body, folder = result
    assert body["overlay_error"] is None
    assert (folder / f"{body['overlay']['id']}.mp4").stat().st_size > 0


def test_empty_room(service, videos):
    assert service.analyze_video(videos["empty_room"])["status"] == "no_person"


def test_unknown_engine_is_refused():
    with pytest.raises(ValueError):
        create_service(None, "typo")
