"""AI 서버 시험: 실제 모델로 영상을 분석하고 응답 형식과 오류 처리를 확인"""

import re

import pytest


def send(client, path, name=None, overlay=False):
    with open(path, "rb") as file:
        return client.post(
            "/predict/video", params={"overlay": overlay},
            files={"file": (name or path.name, file, "video/mp4")},
        )


def metric(client, name):
    match = re.search(rf"^{re.escape(name)} (\S+)$", client.get("/metrics").text, re.M)
    return float(match.group(1)) if match else 0.0


def test_model_is_ready(client):
    body = client.get("/health").json()
    assert body["model_ready"], body["error"]
    assert len(body["model"]["classes"]) == 17


def test_people_are_analyzed_separately(client, videos):
    before = metric(client, 'ai_videos_total{status="ok"}')
    body = send(client, videos["people"]).json()

    assert body["status"] == "ok"
    people = body["predictions"]
    assert len(people) >= 3  # 사진에 크게 나온 사람 3명 이상
    assert len({p["track_id"] for p in people}) == len(people)
    for person in people:
        assert 0 <= person["confidence"] <= 1
        assert person["top3"][0]["action_id"] == person["action_id"]
        assert person["is_uncertain"] == (person["uncertain_reason"] is not None)
        assert person["duration_sec"] == pytest.approx(3, abs=0.3)
    assert metric(client, 'ai_videos_total{status="ok"}') == before + 1


def test_result_video_can_be_downloaded_once(client, videos):
    overlay = send(client, videos["people"], overlay=True).json()["overlay"]
    first = client.get(overlay["url"])
    assert first.status_code == 200
    assert first.content[4:8] == b"ftyp"  # MP4
    assert client.get(overlay["url"]).status_code == 404  # 받아 가면 서버에서 삭제


def test_empty_room_is_not_an_error(client, videos):
    response = send(client, videos["empty_room"])
    assert response.status_code == 200
    assert response.json()["status"] == "no_person"


@pytest.mark.parametrize("video, name, status", [
    ("short", None, 422),
    ("broken", None, 400),
    ("people", "notes.txt", 400),
])
def test_unusable_input_is_explained(client, videos, video, name, status):
    response = send(client, videos[video], name)
    assert response.status_code == status
    assert response.json()["detail"]


@pytest.mark.parametrize("overlay_id", ["../../etc/passwd", "a" * 31, "A" * 32])
def test_overlay_address_cannot_reach_other_files(client, overlay_id):
    assert client.get(f"/overlay/{overlay_id}").status_code == 404


def test_same_video_gives_same_answer(client, videos):
    """앞 영상의 추적 번호나 상태가 다음 영상에 섞이지 않아야 함"""
    first, second = (send(client, videos["people"]).json()["predictions"] for _ in range(2))
    assert [(p["track_id"], p["action_id"], p["confidence"]) for p in first] == \
           [(p["track_id"], p["action_id"], p["confidence"]) for p in second]
