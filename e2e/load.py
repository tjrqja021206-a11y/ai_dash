"""여러 명이 동시에 쓸 때 얼마나 걸리는지 재기

    docker compose up -d --build --wait
    pip install requests opencv-python-headless
    python e2e/load.py people.jpg --users 2 8 --seconds 60

사용자마다 영상을 올리고, 끝나면 바로 다음 영상을 올립니다. 화면에서 기다리는 시간(접수부터 완료까지)과
분당 처리한 영상 수를 잽니다. 가입한 사용자와 작업 기록이 DB에 남으므로 쓰고 있는 DB에서는 실행하지 마세요.
"""

import argparse
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

from run import Person, make_video


def use_service(name, videos, until):
    person, waits, number = Person(name), [], 0
    while time.time() < until:
        started = time.time()
        response = person.submit(videos[number % len(videos)])
        assert response.status_code == 202, response.text[:300]
        job = person.finish(response.json()["id"], seconds=600)
        waits.append((time.time() - started, job["processing_ms"] / 1000))
        number += 1
    return waits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("photo", help="사람이 나온 사진 한 장")
    parser.add_argument("--users", type=int, nargs="+", default=[2, 8])
    parser.add_argument("--seconds", type=int, default=60)
    args = parser.parse_args()

    videos = [make_video(args.photo, 3, 30), make_video(args.photo, 8, 60)]      # 짧은 영상과 긴 영상을 번갈아
    warm = Person("warm")
    for video in videos:                                                        # 첫 실행의 준비 시간은 뺌
        warm.finish(warm.submit(video).json()["id"])

    print("| 동시 사용자 | 분당 처리 | 절반이 끝나는 시간 | 95%가 끝나는 시간 | AI 분석 (중앙값) |\n|:--:|:--:|:--:|:--:|:--:|")
    for users in args.users:
        started = time.time()
        with ThreadPoolExecutor(users) as pool:
            jobs = [pool.submit(use_service, f"u{i}", videos, started + args.seconds) for i in range(users)]
            done = [wait for job in jobs for wait in job.result()]
        elapsed = time.time() - started
        waits = sorted(w for w, _ in done)
        p95 = waits[min(len(waits) - 1, int(0.95 * len(waits)))]
        print(f"| {users}명 | {60 * len(done) / elapsed:.1f}건 | {statistics.median(waits):.1f}초 | {p95:.1f}초 "
              f"| {statistics.median(a for _, a in done):.1f}초 |", flush=True)


if __name__ == "__main__":
    main()
