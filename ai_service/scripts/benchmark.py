"""영상 한 건의 분석 시간을 조건별로 잽니다.

    python scripts/export_openvino.py
    python scripts/benchmark.py 영상.mp4 --repeat 5

같은 PC, 같은 영상으로 엔진(PyTorch, OpenVINO)과 처리 프레임 수(전부, 초당 20장)를 바꿔 가며 비교합니다.
첫 실행은 준비 시간이 섞이므로 버리고, 나머지의 중앙값을 씁니다.
"""

import argparse
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from services import pose_backend  # noqa: E402
from services.action_inference import ActionInferenceService  # noqa: E402
from services.model_loader import load_bundle  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()

    results, find = [], pose_backend.openvino_dir
    for engine in ("pytorch", "openvino"):
        # 변환한 모델이 없는 것처럼 보이게 하면 PyTorch로 실행됨
        pose_backend.openvino_dir = find if engine == "openvino" else (lambda _: Path("/nonexistent"))
        bundle = load_bundle()
        service = ActionInferenceService(bundle)
        assert service.pipeline.engine == engine, service.pipeline.engine
        for fps in (0, 20):
            bundle.project["max_process_fps"] = fps
            times = []
            for i in range(args.repeat + 1):
                body = service.analyze_video(args.video, Path(tempfile.gettempdir()) / "bench")
                if i:
                    times.append((body["processing_ms"] / 1000, body["total_ms"] / 1000))
            results.append((engine, fps, *(statistics.median(t) for t in zip(*times)), len(body["predictions"])))

    base = results[0][2]
    print("| 엔진 | 처리 프레임 | 분석 | 결과 영상까지 | 분석 속도 | 찾은 사람 |\n|---|---|---|---|---|---|")
    for engine, fps, analyze, total, people in results:
        print(f"| {engine} | {'초당 ' + str(fps) + '장' if fps else '전부'} | {analyze:.2f}초 | {total:.2f}초 "
              f"| {base / analyze:.1f}배 | {people}명 |")


if __name__ == "__main__":
    main()
