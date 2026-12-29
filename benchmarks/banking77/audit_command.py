"""`rubricless audit` end to end: live local candidates, and the dataset's label answers the page over HTTP.

Production is the saved Qwen3 8B run (`run.py --n-sample 1500`); feedback is simulated. Needs Ollama.

    python benchmarks/banking77/audit_command.py
"""
import json
import statistics
import threading
import urllib.request

import audit_replay as ar
from audit_llm import setup
from run import ALT, BASE, HERE

from rubricless.agent import AgentSpec
from rubricless.gate import Audit, format_result, make_server, save
from rubricless.score import make_candidate

pool, preds = setup()
truth = dict(pool)
work = HERE / "out" / "audit_command"
work.mkdir(parents=True, exist_ok=True)
logs = ar.make_logs(pool, preds["qwen3-8b"], seed=1, rubber=0.0)
path = work / "logs.jsonl"
path.write_text("".join(r.model_dump_json() + "\n" for r in logs), encoding="utf-8")
spec = AgentSpec(agent="banking", description="Classify the banking customer message.", output=sorted(set(truth.values())),
                 gate={"max_worse": 0.05})
for name, text in (("base", BASE), ("alt", ALT)):
    (work / f"{name}.txt").write_text(text, encoding="utf-8")
cands = [make_candidate(f"ollama:{m}@{work / p}.txt", spec) for m, p in
         (("qwen3:0.6b", "base"), ("qwen3:4b-instruct", "base"), ("qwen3:8b", "alt"))]
audit = Audit(spec, path, cands, 500, runs_dir=work)
server = make_server(audit)
threading.Thread(target=server.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{server.server_port}"
asked = 0
while not (item := json.loads(urllib.request.urlopen(url + "/pair").read())).get("done"):
    body = json.dumps({"n": item["n"], "label": truth[item["input"]], "seconds": 0}).encode()
    urllib.request.urlopen(urllib.request.Request(url + "/save", body, {"Content-Type": "application/json"})).read()
    asked += 1
server.shutdown()
print(format_result(save(audit), audit.no_reply))
print(f"labels asked from the person: {asked} (at most {len(audit.asks)})")
for c in cands:
    d = [(audit.outputs[c.name][i] != truth[audit.logs[i].input]) - (audit.logged[i] != truth[audit.logs[i].input]) for i in audit.draw]
    print(f"  true difference on the {len(d)} logs  {c.name}: {statistics.fmean(d):+.3f}")
