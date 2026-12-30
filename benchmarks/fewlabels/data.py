"""Two small public sets with few labels, their agent files, and the saved answers of the candidates."""
import gzip
import json
import random
import sys
import urllib.request
from pathlib import Path

from rubricless.agent import AgentSpec
from rubricless.score import answers_file, collect, make_candidate

HERE = Path(__file__).parent
DATA, OUT = HERE / "data", HERE / "out"
MASSIVE = {  # scenario -> (label, description)
    "calendar": ("일정", "일정이나 약속을 만들고 바꾸고 묻는다"), "play": ("재생", "음악, 라디오, 팟캐스트, 오디오북, 게임을 튼다"),
    "qa": ("질문", "사실, 계산, 환율, 뜻을 묻는다"), "email": ("메일", "메일을 쓰고 읽고 찾는다. 연락처를 묻거나 추가한다"),
    "iot": ("가전", "조명, 청소기, 커피머신 같은 집 안 기기를 다룬다"), "weather": ("날씨", "날씨와 기온을 묻는다"),
    "transport": ("교통", "택시와 기차표, 길과 교통 상황"), "lists": ("목록", "할 일이나 장보기 같은 목록을 만들고 고친다")}
SPECS = {
    "massive": AgentSpec(agent="음성 비서 분류", description="스마트 스피커에 말한 요청을 담당 기능으로 보낸다.", output=dict(MASSIVE.values())),
    "mixsnips": AgentSpec(agent="assistant request tagger", description="Tags what a user asks a voice assistant to do. One message may hold several requests.",
                          multiple=True, output={
                              "AddToPlaylist": "add a song or artist to a playlist", "BookRestaurant": "reserve a table", "GetWeather": "weather at a place or time",
                              "PlayMusic": "play a song, artist, album or service", "RateBook": "give a book a rating",
                              "SearchCreativeWork": "find a work by its title: a show, book, game, song or picture",
                              "SearchScreeningEvent": "film showings, times and cinemas"})}
PROD = "ollama:qwen3:1.7b"
MODELS = {"massive": ["ollama:qwen3:0.6b", PROD, f"{PROD}@names", "ollama:qwen3:4b-instruct", "ollama:qwen3:8b", "ollama:qwen3:8b@names"],
          "mixsnips": ["ollama:qwen3:0.6b", PROD, "ollama:qwen3:4b-instruct", "ollama:qwen3:8b"]}
URL = {"massive.json.gz": "https://huggingface.co/datasets/mteb/amazon_massive_scenario/resolve/main/train/ko.json.gz",
       "mixsnips.txt": "https://raw.githubusercontent.com/LooperXX/AGIF/master/data/MixSNIPS_clean/test.txt"}


def load(name):
    """[(text, right answer)], the same draw every time."""
    file = DATA / ("massive.json.gz" if name == "massive" else "mixsnips.txt")
    if not file.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL[file.name], file)
    rows = {}
    if name == "massive":
        for line in gzip.open(file, "rt", encoding="utf-8"):
            r = json.loads(line)
            if r["label"] in MASSIVE:
                rows[r["text"]] = MASSIVE[r["label"]][0]
    else:
        for block in file.read_text(encoding="utf-8").strip().split("\n\n"):
            *words, intents = block.strip().split("\n")
            rows[" ".join(w.split(" ")[0] for w in words)] = SPECS[name].read(intents.replace("#", ","))
    return random.Random(0).sample(sorted(rows.items()), 1000 if name == "massive" else 500)


def candidates(name):
    OUT.mkdir(exist_ok=True)
    (OUT / "names").write_text("Classify the message.", encoding="utf-8")
    return {m: make_candidate(m.replace("@names", f"@{OUT / 'names'}"), SPECS[name]) for m in MODELS[name]}


def answers(name, rows=None, tag="real"):
    """{candidate: [answer per row]}; asks the models only for what is missing."""
    spec, rows = SPECS[name], rows or load(name)
    folder = OUT / f"{name}-{tag}"
    folder.mkdir(parents=True, exist_ok=True)
    texts = {str(i): x for i, (x, _) in enumerate(rows)}
    out = {}
    for m, c in candidates(name).items():
        got = collect(c, texts, list(texts), answers_file(folder, c, spec), spec)
        out[m] = [spec.read(got[str(i)]) if str(i) in got else "__invalid__" for i in range(len(rows))]
    return out


if __name__ == "__main__":
    for name in sys.argv[1:] or SPECS:
        rows = load(name)
        for m, a in answers(name).items():
            print(f"{name} {m}: {sum(x == y for x, (_, y) in zip(a, rows)) / len(rows):.1%} right, "
                  f"{a.count('__invalid__') / len(a):.1%} unreadable", flush=True)
