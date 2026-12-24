"""Generate docs/assets/architecture.{en,ko}.svg.

    python docs/assets/make_architecture.py

Boxes with dashed borders are not implemented (planned or on hold).
"""
from pathlib import Path
from xml.sax.saxutils import escape

FONT = "Inter, -apple-system, 'Segoe UI', 'Apple SD Gothic Neo', 'Noto Sans KR', Helvetica, Arial, sans-serif"
INK, QUIET, EDGE = "#111827", "#6B7280", "#9CA3AF"
IN_FILL, IN_STROKE = "#F9FAFB", "#D1D5DB"
EN_FILL, EN_STROKE = "#EEF2FF", "#6366F1"

TEXT = {
    "en": {
        "logs": ("Production logs", "input · output · feedback signals"),
        "cands": ("Candidates", "prompt × model, versioned"),
        "reward": ("Reward definition", "a few signal weights, versioned"),
        "engine": "Evaluation engine",
        "router": ("Judgment router", "constraint  →  exact match  →  human correction  →  estimate"),
        "knn": ("KNN", "offline baseline"),
        "llm": ("LLM judge", "log examples in context"),
        "fb": ("Feedback-derived judge", "criteria from edits"),
        "pfn": ("PFN-OPE", "pretrained estimator"),
        "queue": ("Labeling by people", "random draw · disagreements"),
        "gold": ("Gold labels", "PPI uses the random draw only"),
        "calib": ("Calibration", "rank agreement · PPI"),
        "dash": ("Dashboard", "trends · drift alerts"),
        "reg": ("Run registry", "run_id = hash of versions"),
        "gate": ("Release gate", "pass · hold · more labels"),
        "legend": "not built",
    },
    "ko": {
        "logs": ("운영 로그", "입력 · 출력 · 피드백 신호"),
        "cands": ("후보", "프롬프트 × 모델, 버전 관리"),
        "reward": ("보상 정의", "신호 가중치 몇 줄, 버전 관리"),
        "engine": "평가 엔진",
        "router": ("판정 라우터", "제약  →  기존 출력 일치  →  사람 정정  →  추정"),
        "knn": ("KNN", "오프라인 기준선"),
        "llm": ("LLM judge", "로그 예시를 컨텍스트로"),
        "fb": ("피드백 유도 judge", "고친 출력에서 기준 추출"),
        "pfn": ("PFN-OPE", "사전학습 평가기"),
        "queue": ("사람의 라벨링", "무작위 표본 · 갈린 건"),
        "gold": ("정답 라벨", "PPI에는 무작위 표본만"),
        "calib": ("보정", "순위 일치 · PPI"),
        "dash": ("대시보드", "추세 · 드리프트 경보"),
        "reg": ("실행 레지스트리", "run_id = 버전 해시"),
        "gate": ("배포 게이트", "통과 · 보류 · 추가 라벨"),
        "legend": "미구현",
    },
}


def box(x, y, w, h, title, sub, engine=False, planned=False):
    fill, stroke = (EN_FILL, EN_STROKE) if engine else (IN_FILL, IN_STROKE)
    dash = ' stroke-dasharray="6 5"' if planned else ""
    cx = x + w / 2
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="1.5"{dash}/>'
        f'<text x="{cx}" y="{y + h / 2 - 3}" text-anchor="middle" font-size="15" '
        f'font-weight="600" fill="{INK}">{escape(title)}</text>'
        f'<text x="{cx}" y="{y + h / 2 + 17}" text-anchor="middle" font-size="12.5" '
        f'fill="{QUIET}">{escape(sub)}</text>'
    )


def arrow(d):
    return f'<path d="{d}" fill="none" stroke="{EDGE}" stroke-width="1.5" marker-end="url(#a)"/>'


def line(d):
    return f'<path d="{d}" fill="none" stroke="{EDGE}" stroke-width="1.5"/>'


def render(lang: str) -> str:
    t = TEXT[lang]
    W, H = 960, 612
    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="{FONT}" role="img" aria-label="rubricless architecture">',
        f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="{EDGE}"/></marker></defs>',
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="16" fill="#FFFFFF" stroke="#E5E7EB"/>',
        # inputs
        box(40, 32, 260, 64, *t["logs"]),
        box(350, 32, 260, 64, *t["cands"]),
        box(660, 32, 260, 64, *t["reward"]),
        arrow("M170 96V126"), arrow("M480 96V126"), arrow("M790 96V126"),
        # engine
        f'<rect x="40" y="128" width="880" height="232" rx="14" fill="none" '
        f'stroke="{EN_STROKE}" stroke-width="1.5" stroke-dasharray="4 4"/>',
        f'<text x="60" y="154" font-size="14" font-weight="600" fill="{EN_STROKE}">{escape(t["engine"])}</text>',
        box(60, 166, 840, 60, *t["router"], engine=True),
        line("M480 226V246"), line("M157 246H803"),
        arrow("M157 246V266"), arrow("M372 246V266"), arrow("M587 246V266"), arrow("M803 246V266"),
        box(60, 268, 195, 72, *t["knn"], engine=True),
        box(275, 268, 195, 72, *t["llm"], engine=True),
        box(490, 268, 195, 72, *t["fb"], engine=True, planned=True),
        box(705, 268, 195, 72, *t["pfn"], engine=True, planned=True),
        # calibration
        arrow("M170 360V398"), arrow("M790 360V398"),
        box(40, 400, 260, 64, *t["queue"]),
        arrow("M300 432H348"),
        box(350, 400, 260, 64, *t["gold"]),
        arrow("M610 432H658"),
        box(660, 400, 260, 64, *t["calib"]),
        # outputs
        arrow("M790 464V494"),
        box(660, 496, 260, 64, *t["gate"], planned=True),
        arrow("M660 528H612"),
        box(350, 496, 260, 64, *t["reg"]),
        arrow("M350 528H302"),
        box(40, 496, 260, 64, *t["dash"], planned=True),
        # legend
        f'<rect x="40" y="580" width="28" height="14" rx="3" fill="none" stroke="{QUIET}" '
        f'stroke-width="1.5" stroke-dasharray="4 3"/>',
        f'<text x="76" y="592" font-size="12.5" fill="{QUIET}">{escape(t["legend"])}</text>',
        "</svg>",
    ]
    return "\n".join(p) + "\n"


if __name__ == "__main__":
    here = Path(__file__).parent
    for lang in TEXT:
        (here / f"architecture.{lang}.svg").write_text(render(lang), encoding="utf-8")
        print(f"wrote architecture.{lang}.svg")
