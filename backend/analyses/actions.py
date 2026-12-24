"""모델이 출력하는 17개 동작 (ai_service/models/action_classes.csv와 같은 순서·이름).

Django는 AI 모델을 직접 읽지 않으므로 화면·대시보드용 목록만 여기에 둡니다.
"""

ACTIONS = [
    ("A001", "kiosk_tap", "키오스크 두드리기"),
    ("A002", "throw_one_hand", "한손 물건 던지기"),
    ("A003", "front_kick", "앞차기"),
    ("A004", "grab_shake", "잡고 흔들기"),
    ("A005", "push", "밀치기"),
    ("A006", "swing", "휘두르기"),
    ("A007", "sit_floor", "바닥에 앉기"),
    ("A008", "sit_on_object", "위에 앉기"),
    ("A009", "lie_forward", "앞으로 눕기"),
    ("A010", "lie_backward", "뒤로 눕기"),
    ("A011", "body_slam", "몸통 박치기"),
    ("A012", "crouch_take_item", "쪼그려 물건 빼내기"),
    ("A013", "shotgun", "샷건"),
    ("A014", "vomit", "구토"),
    ("A015", "fall_sideways", "옆으로 쓰러지기"),
    ("A016", "fall_backward", "뒤로 넘어지기"),
    ("A017", "fall_forward", "앞으로 넘어지기"),
]

# 사용자가 결과를 확인할 때, 영상 속 동작이 17개 중에 없으면 고르는 값
NOT_LISTED = "NONE"

ACTION_CHOICES = [(action_id, f"{action_id} {name}") for action_id, _, name in ACTIONS]
ACTION_NAMES = {action_id: name for action_id, _, name in ACTIONS}
ACTION_LABELS = {action_id: label for action_id, label, _ in ACTIONS}
