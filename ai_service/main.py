"""FastAPI AI 추론 서버.

실행 (ai_service 폴더에서):
    uvicorn main:app --host 0.0.0.0 --port 8001

- 서버 시작 시 모델을 한 번 로드해 app.state.service에 보관하고 요청마다 재사용합니다.
- ACTION_ENGINE으로 동작 판단 모델을 고릅니다: hybrid(기본, Random Forest) / ensemble(팀 모델)
- 이 서버는 DB에 접근하지 않습니다. 결과 저장은 Django의 Celery Worker가 담당합니다.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from routers import predictions
from services.action_inference import ActionInferenceService
from services.live_pose import LivePose
from services.model_loader import load_bundle

logger = logging.getLogger("uvicorn.error")


def create_service(bundle, engine: str):
    if engine == "hybrid":
        return ActionInferenceService(bundle)
    if engine == "ensemble":
        from services.ensemble_inference import EnsembleInferenceService  # 고를 때만 모델을 읽음

        return EnsembleInferenceService(bundle)
    raise ValueError(f"ACTION_ENGINE은 hybrid 또는 ensemble이어야 합니다: {engine!r}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = None
    app.state.live = None
    app.state.load_error = None
    try:
        bundle = load_bundle()
        app.state.service = create_service(bundle, os.getenv("ACTION_ENGINE", "hybrid"))
        # 카메라 미리보기 전용 YOLO (영상 분석과 따로 돌아가게 별도 객체)
        app.state.live = LivePose(
            bundle.pose_model_path,
            app.state.service.device,
            int(bundle.project.get("image_size", 640)),
            float(bundle.project.get("person_confidence", 0.25)),
        )
        logger.info("모델 준비 완료: %s", app.state.service.summary()["model_type"])
    except Exception as error:  # 모델이 없어도 서버는 떠서 /health로 원인을 보여줌
        app.state.load_error = str(error)
        logger.exception("모델 로드 실패")
    yield


app = FastAPI(
    title="Vision Action AI Service",
    description="YOLO Pose + Random Forest(Motion Capture 17개 동작) 영상 추론 API",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(predictions.router)


@app.get("/metrics", tags=["health"], summary="Prometheus 지표")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health", tags=["health"], summary="서버·모델 준비 상태")
def health(request: Request):
    service = request.app.state.service
    return {
        "status": "ok" if service else "error",
        "model_ready": service is not None,
        "error": request.app.state.load_error,
        "pose_engine": service.engine if service else None,
        "model": service.summary() if service else None,
    }
