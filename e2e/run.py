"""서비스 전체를 띄워 놓고 사용자처럼 써 보는 시험

    ./setup.sh
    docker compose --profile monitoring up -d --build --wait
    pip install requests opencv-python-headless
    python e2e/run.py people.jpg        # 사람이 나온 사진 한 장

가짜로 대체한 부분이 없습니다. 영상 업로드부터 AI 분석, 결과 저장, 지표 수집까지 실제로 거치고,
중간에 처리 서버를 강제로 끄거나 Redis를 멈춰 봅니다.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
WEB = "http://localhost:8000"
API = f"{WEB}/api/v1/analyses/"
PROMETHEUS = "http://localhost:9090"
report: list[tuple[str, str]] = []


def compose(*args):
    subprocess.run(["docker", "compose", "--profile", "monitoring", *args],
                   cwd=ROOT, check=True, capture_output=True, text=True)


def wait_for(what, check, seconds=180, every=0.5):
    """check가 참인 값을 돌려줄 때까지 기다립니다."""
    until = time.time() + seconds
    while time.time() < until:
        if value := check():
            return value
        time.sleep(every)
    raise AssertionError(f"{seconds}초 안에 끝나지 않음: {what}")


def make_video(photo: str, seconds: float, fps: float) -> Path:
    """사진을 조금씩 움직여 걸어 다니는 카메라로 찍은 듯한 영상을 만듭니다."""
    image = cv2.imread(photo)
    width, height = 720, 960
    path = Path(tempfile.mkdtemp()) / f"{seconds:g}s_{fps:g}fps.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    room_y, room_x = image.shape[0] - height, image.shape[1] - width
    for i in range(int(seconds * fps)):
        angle = np.pi * i / fps
        x = int(room_x / 2 * (1 + 0.8 * np.sin(angle)))
        y = int(room_y / 2 * (1 + 0.8 * np.cos(angle)))
        writer.write(image[y:y + height, x:x + width])
    writer.release()
    return path


class Person:
    """브라우저처럼 로그인 쿠키와 CSRF 토큰을 쓰는 사용자"""

    def __init__(self, name):
        self.http = requests.Session()
        page = f"{WEB}/accounts/signup/"
        self.http.get(page)
        password = f"pw-{name}-{os.urandom(4).hex()}"
        response = self.http.post(page, data={
            "username": f"{name}_{os.urandom(3).hex()}", "password1": password, "password2": password,
            "csrfmiddlewaretoken": self.http.cookies["csrftoken"],
        }, headers={"Referer": page})
        assert "sessionid" in self.http.cookies, response.text[:500]

    def submit(self, video):
        with open(video, "rb") as file:
            return self.http.post(
                API, data={"input_type": "UPLOAD"}, files={"video": (video.name, file, "video/mp4")},
                headers={"X-CSRFToken": self.http.cookies["csrftoken"], "Referer": WEB}, timeout=30,
            )

    def job(self, job_id):
        return self.http.get(f"{API}{job_id}/").json()

    def finish(self, job_id, seconds=240):
        job = wait_for(f"작업 #{job_id}", lambda: (j := self.job(job_id))["is_finished"] and j, seconds)
        assert job["status"] == "SUCCESS", job["error_message"]
        return job


def step(title):
    def wrap(function):
        def run(*args):
            started = time.time()
            detail = function(*args) or ""
            report.append((title, detail))
            print(f"✔ {title} ({time.time() - started:.1f}초) {detail}", flush=True)
        return run
    return wrap


@step("영상을 올리면 사람마다 결과가 나온다")
def upload(owner, video):
    started = time.time()
    response = owner.submit(video)
    answered = time.time() - started
    assert response.status_code == 202, response.text
    job = owner.finish(response.json()["id"])
    assert len(job["predictions"]) >= 3, job
    assert job["overlay_url"]
    return f"접수 응답 {answered:.2f}초, 분석 {job['processing_ms'] / 1000:.1f}초, {len(job['predictions'])}명"


@step("남의 영상은 볼 수 없고, 내 영상은 중간부터 재생된다")
def privacy(owner, other, video):
    job = owner.finish(owner.submit(video).json()["id"])
    for key in ("video_url", "overlay_url"):
        url = WEB + job[key]
        assert requests.get(url).status_code == 403
        assert other.http.get(url).status_code == 404
        part = owner.http.get(url, headers={"Range": "bytes=0-99"})
        assert (part.status_code, len(part.content)) == (206, 100)
    assert owner.http.get(f"{WEB}/media/overlays/overlay_job_{job['id']}.mp4").status_code == 404


@step("분석 중에 처리 서버가 강제로 꺼져도 작업이 이어진다")
def worker_crash(owner, video):
    job_id = owner.submit(video).json()["id"]
    wait_for("분석 시작", lambda: owner.job(job_id)["stage"] == "AI 분석 중", every=0.1)
    compose("kill", "--signal", "SIGKILL", "celery")
    assert owner.job(job_id)["status"] == "STARTED"
    crashed = time.time()
    compose("up", "-d", "celery")
    job = owner.finish(job_id)
    assert job["attempt"] == 2, job["attempt"]
    return f"꺼진 뒤 {time.time() - crashed:.0f}초 만에 {job['attempt']}번째 시도로 완료"


@step("작업 큐가 멈추면 바로 안내하고, 돌아오면 다시 받는다")
def queue_down(owner, video):
    compose("stop", "redis")
    try:
        started = time.time()
        response = owner.submit(video)
        waited = time.time() - started
        assert response.status_code == 503, (response.status_code, response.text[:300])
        assert owner.job(response.json()["id"])["status"] == "FAILURE"
    finally:
        compose("up", "-d", "--wait", "redis")
    owner.finish(owner.submit(video).json()["id"])
    return f"{waited:.1f}초 만에 503 안내"


@step("한 사람이 몰아서 올려도 다른 사람이 기다리지 않게 제한한다")
def limit(owner, video):
    codes = [owner.submit(video).status_code for _ in range(5)]
    assert codes.count(202) == 3 and codes.count(429) == 2, codes


def query(expr):
    body = requests.get(f"{PROMETHEUS}/api/v1/query", params={"query": expr}).json()
    assert body["status"] == "success", body
    return body["data"]["result"]


@step("지표가 모이고 대시보드의 모든 그래프에 값이 있다")
def monitoring():
    for job in ("ai", "jobs"):
        assert query(f'up{{job="{job}"}}')[0]["value"][1] == "1"
    wait_for("복구 지표", lambda: any(
        float(r["value"][1]) >= 1 for r in query("vision_recent_recovered_jobs")), 60)
    rules = requests.get(f"{PROMETHEUS}/api/v1/rules").json()["data"]["groups"][0]["rules"]
    assert all(r["health"] == "ok" for r in rules), rules

    dashboard = json.loads((ROOT / "monitoring/grafana/dashboards/vision.json").read_text())
    empty = [p["title"] for p in dashboard["panels"] for t in p["targets"] if not query(t["expr"])]
    assert not empty, f"값이 없는 그래프: {empty}"

    password = next(line.split("=", 1)[1].strip() for line in (ROOT / ".env").read_text().splitlines()
                    if line.startswith("GRAFANA_PASSWORD="))
    found = requests.get("http://localhost:3000/api/dashboards/uid/vision", auth=("admin", password))
    assert found.status_code == 200, found.text[:300]
    return f"그래프 {len(dashboard['panels'])}개, 경고 규칙 {len(rules)}개"


def main():
    short, long = make_video(sys.argv[1], 3, 30), make_video(sys.argv[1], 8, 60)
    owner, other = Person("owner"), Person("other")
    upload(owner, short)
    privacy(owner, other, short)
    worker_crash(owner, long)
    queue_down(owner, short)
    limit(other, short)
    monitoring()

    if summary := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as file:
            file.write("## 통합 시험\n\n| 확인한 상황 | 결과 |\n|---|---|\n")
            file.writelines(f"| {title} | ✅ {detail} |\n" for title, detail in report)


if __name__ == "__main__":
    main()
