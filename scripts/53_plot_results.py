from __future__ import annotations

# ====================================================
# 53번. 17개 동작 결과를 그림으로 저장
# ====================================================
# 입력: reports/motion_capture/clip_predictions.csv (48번 결과)
# 출력: reports/motion_capture/confusion_matrix.png
#
# 사람 교차 시험에서 hybrid 모델이 영상 255개를 어떻게 판정했는지 보여 줍니다.
# 대각선이 맞힌 영상, 나머지가 틀린 영상입니다. (동작마다 15개)

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "motion_capture"

INK, MUTED, SURFACE = "#1a1a19", "#6b6a66", "#ffffff"
BLUES = LinearSegmentedColormap.from_list("blues", ["#e3eefb", "#2a78d6", "#0d366b"])

# 설치된 한글 글꼴을 하나 골라 씁니다.
installed = {font.name for font in font_manager.fontManager.ttflist}
for name in ("Noto Sans CJK KR", "Noto Sans CJK JP", "Malgun Gothic", "AppleGothic"):
    if name in installed:
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    table = pd.read_csv(REPORT_DIR / "clip_predictions.csv", encoding="utf-8-sig")
    table = table[(table["test"] == "person") & (table["condition"] == "hybrid")]
    names = table.drop_duplicates("action_id").set_index("action_id")["action"].sort_index()
    matrix = (
        pd.crosstab(table["action_id"], table["predicted"])
        .reindex(index=names.index, columns=names.index, fill_value=0)
        .to_numpy()
    )
    count = len(names)

    figure, axis = plt.subplots(figsize=(9.6, 8.2), facecolor=SURFACE)
    # 0인 칸은 색을 칠하지 않아 틀린 곳이 눈에 띄게 합니다.
    axis.pcolormesh(
        np.ma.masked_equal(matrix, 0), cmap=BLUES, vmin=1, vmax=15,
        edgecolors=SURFACE, linewidth=2,
    )
    for row, column in zip(*np.nonzero(matrix)):
        value = matrix[row, column]
        axis.text(
            column + 0.5, row + 0.5, value, ha="center", va="center", fontsize=11,
            fontweight="bold" if row == column else "normal",
            color="white" if value >= 7 else INK,
        )

    ticks = np.arange(count) + 0.5
    axis.set_xticks(ticks, names, rotation=45, ha="right", rotation_mode="anchor")
    axis.set_yticks(ticks, names)
    axis.set_xlim(0, count)
    axis.set_ylim(count, 0)
    axis.set_aspect("equal")
    axis.set_xlabel("모델이 답한 동작", color=MUTED, fontsize=11)
    axis.set_ylabel("실제 동작", color=MUTED, fontsize=11)
    axis.tick_params(length=0, colors=INK, labelsize=10.5)
    axis.set_facecolor("#f7f7f5")
    for spine in axis.spines.values():
        spine.set_visible(False)

    correct = int(np.trace(matrix))
    figure.suptitle(
        f"처음 보는 사람의 영상 {matrix.sum()}개 중 {correct}개를 맞힘 "
        f"({correct / matrix.sum():.1%})",
        fontsize=15, fontweight="bold", color=INK, x=0.02, ha="left",
    )
    figure.tight_layout()
    path = REPORT_DIR / "confusion_matrix.png"
    figure.savefig(path, dpi=130, facecolor=SURFACE)
    print(path)


if __name__ == "__main__":
    main()
