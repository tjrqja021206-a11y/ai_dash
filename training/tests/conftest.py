"""번호로 시작하는 스크립트(48번)를 시험에서 불러오기 위한 준비"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def motion():
    """48번 스크립트. 이름이 숫자로 시작해 일반 import를 쓸 수 없습니다."""
    path = ROOT / "scripts" / "48_test_motion_capture_actions.py"
    spec = importlib.util.spec_from_file_location("motion48", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def config(motion):
    return json.loads(motion.CONFIG_PATH.read_text(encoding="utf-8"))
