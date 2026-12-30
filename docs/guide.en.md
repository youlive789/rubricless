# Starting a new agent

**English** · [한국어](guide.ko.md)

How to **write a short rubric, turn it into an eval set, and choose between candidates** before there is a single production log.

| Step | What a person does | Command |
| --- | --- | --- |
| 1. Write the rubric | describe the agent and its labels (or principles) in one file | — |
| 2. Check the rubric | read a few generated messages, fix vague descriptions | `rubricless generate --n 12` |
| 3. Make the eval set | delete odd messages | `rubricless generate` |
| 4. Choose a candidate | labels: read the result. Free text: pick the better of two answers | `rubricless score`, `compare` |
| 5. After launch | label about 100 real inputs (labels only) | `rubricless label` |

## 1. Write the rubric

Here a rubric is not a detailed scoring sheet but **one short YAML file per agent**. Leave detailed criteria out: adding one for every edge case is exactly what rubricless tries to avoid.

First decide which kind of task it is. **If two people who know the job would give the same answer to the same input, it has labels.** Otherwise it is free text.

**An agent that does both** (say, picks the team for an e-mail and also drafts the reply) gets two files: labels in `route.yaml`, `output: text` with principles in `reply.yaml`. Evaluate them separately, and split the candidate prompts the same way. How the two steps work together has to be checked separately.

### One right answer (labels)

```yaml
# router.yaml
agent: support ticket router
description: Sends messages from online shop customers to the right team.
output:
  shipping: delivery status, delays, address changes. Pickup of returned goods is refund
  refund: refunds, returns, exchanges, including pickup of returned goods
  payment: failed or double payments, receipts
  other: anything that fits none of the above
```

- Give each label one line. **The border with the label it is confused with** matters more than a list of what belongs.
- Keep a label (`other`) for inputs that fit nowhere. Without one they end up under some other label and nobody notices.
- If two labels fit the same message, merge them or say which one wins.
- **If one input can hold two requests, write the rule in `description`**, for example "If there are several requests, the first one decides." This is common in long inputs such as e-mails. With the rule, `generate` writes such messages too, and people label them the same way. If the agent must return both labels, add `multiple: true` instead (below).
- Quote `yes`, `no`, `on`, `off` and numbers; YAML reads them as something else.

**Several labels at once.** With `multiple: true` in the file an answer is a set of labels: `shipping, refund`. Order does not matter, and an answer counts as right only when the whole set is. `generate` then writes messages for single labels and for pairs, and the label page lets you pick more than one. If a label never goes with another, say so in its description. Labels must not contain commas, and `gate.costs` does not work with it. An agent's logs may hold `a, b` or `["a", "b"]`.

### No single right answer (free text)

```yaml
# reply.yaml
agent: shop support replies
description: Writes replies to customers of an online shop.
output: text
principles:
  - Never promise a refund or compensation that is not confirmed.
  - Say so when something is unknown, and tell how to find out.
  - Make the customer's next step obvious.
```

Three to five principles are enough. Keep to **what causes real trouble when broken**, one per line.

| Instead of | Write |
| --- | --- |
| Be kind and accurate (true of any answer) | Say so when something is unknown, and tell how to find out |
| Start with "Dear customer" (style rules belong in the prompt) | Make the customer's next step obvious |
| Refund within 7 days, except sale items … (business rules belong in the prompt) | Never promise a refund or compensation that is not confirmed |

Principles are used in two places: `generate` writes **messages that make them hard to keep**, and they are part of the default prompt when `score` gets no prompt file. **They are not used to grade answers automatically.** In our test a person agreed with only 1 of 20 violations an LLM reported ([record](experiments/principles-pilot.md), Korean). Principles in a label agent's file are not used.

### Let an LLM draft it

If you already have a system prompt or a job description, paste it into an LLM with the text below. **A person must correct the draft before it is used**: an LLM can invent plausible borders. Settle everything it left as `# CHECK:`, and make sure no comment ended up in the list of principles. Put the decisions **into the candidates' system prompt too**: where the description was unclear, candidates will contradict each other.

```text
Read the agent description below and write one YAML file. Output only the YAML.

- agent: a short name
- description: what it does, in one sentence
- output: if it picks one of a fixed set of labels, the shape below. A label is a short name only, without a leading "-". The description states the border with the label it is most easily confused with. If it writes text, output: text
  output:
    label1: "one-line description"
    label2: "one-line description"
- principles: only when output is text. Three to five things that cause real trouble when broken, one per line. No style rules and no detailed business rules

Do not invent rules that the description does not contain. Leave what a person must decide as comment lines starting with "# CHECK:" at the very end of the file, not in quotes and not as list items.
Put every string value in double quotes, except output: text.

Agent description:
(paste here)
```

## 2. Check the rubric

Generate a few messages and read them. For labels, also check that `expected` holds the label name only, not its description.

```bash
pip install -e ".[yaml]"
rubricless generate router.yaml --client claude-code:MODEL --n 12 --out try.jsonl
```

- If you disagree with a label, it is usually **the label's description that is vague**, not the message. Fix it and generate again (with a new `--out`).
- If many messages are not what a real customer would write, say more in `description` about who uses the agent and where.

For example, "I requested a return, when will the courier pick it up?" could be shipping or refund. The `router.yaml` above settles that border.

`--client` takes `anthropic:`, `openai:`, `ollama:` or `claude-code:` (your own Claude Code login, for personal use) and a model. Choose **a model that is not a candidate**: it may do better on its own messages than it should.

## 3. Make the eval set

```bash
rubricless generate router.yaml --client claude-code:MODEL   # router.eval.jsonl
rubricless generate reply.yaml --client claude-code:MODEL    # reply.eval.jsonl
```

| | What it writes | Default size |
| --- | --- | --- |
| Labels | messages with the right label (`expected`); half are ordinary (`ordinary`), half are long, vague or close to another label (`hard`) | 100, or 4 per label if there are many |
| Free text | messages only; with principles, half are ordinary (`ordinary`) and half make the principles hard to keep (`testing`) | 50 |

If you have no model to spare and the writer is also a candidate, read its score as too good. `score` reminds you of it.

If the agent works in a chat, say so in `description` ("a few sentences, no greeting or signature"), or the hard messages come out as long e-mails.

There is one message per line, so open the file in an editor and delete the odd ones. Read the first set in full. For later sets of the same rubric, reading what `--misses` prints is enough: in [our trial](experiments/helpdesk-trial.md) (Korean) one person read 298 labeled messages in three sets, deleted 7 and changed no label. An existing file is never overwritten.

## 4. Choose a candidate

A candidate is a `MODEL` or a `MODEL@PROMPT_FILE`. Without a prompt file, the rubric file becomes the prompt.

**If your agent does more than send one prompt** (looks up documents, uses tools, checks its answer), test the agent itself with `run:COMMAND@VERSION`:

```bash
rubricless score reply.yaml reply.eval.jsonl "run:python agent.py --reply@v1" "run:python agent.py --reply --model haiku@v1-haiku"
```

- The command runs once per message, reads the message from stdin and prints only the answer to stdout, both in UTF-8. For labels it prints the label. An error exit counts as no reply. Up to four run at once.
- Answers are kept under the version name. **Give a new name whenever the code, prompts or documents change**, or you will see the old answers.
- It works in `audit` too.

For a `MODEL@PROMPT_FILE` with labels, `score` adds one line after your prompt (`Allowed labels: ... Reply with exactly one label.`) and prints it with the result. Production has to send the same line, or it runs a different prompt than the one you tested. Ollama models run with temperature 0, seed 0, thinking off and a context of 8192 tokens.

### Labels

```bash
rubricless score router.yaml router.eval.jsonl ollama:qwen3:8b ollama:qwen3:8b@v2.txt anthropic:MODEL
```

Drop the candidates marked `worse than the best`. `not told apart` does not mean they are equally good; it means **this set cannot tell**. Do not name a winner because of a few more right answers. In [our banking77 test](experiments/golden-set-banking77.md) (Korean) a generated set ordered candidates at least 5 points apart correctly, but swapped two that were 3.5 points apart, and its accuracy numbers were off by up to 16 points. That is why no percentage is shown.

**When the candidates left are not told apart,** decide on something else, and write down which before you look: the errors that cost most (`--misses` counts them per label, for example missed security reports), then price, speed, and what is simplest to run. Real inputs after launch settle the rest.

**Add `--misses` to see where candidates went wrong.** It uses the answers already collected and makes no new calls.

```bash
rubricless score router.yaml router.eval.jsonl ollama:qwen3:8b ollama:qwen3:8b@v2.txt --misses
```

| What you see | What to do |
| --- | --- |
| a message every candidate got wrong | suspect the expected label or the border in the rubric first |
| errors on one border (`most often wrong: refund -> shipping 8`) | state that border in the candidate prompt and run it as a new candidate |
| many errors on one costly label (`missed per label`) | compare the candidates on that label, not on the total |
| errors all over | more likely the model's limit than the prompt's |

Once you have fixed a prompt by looking at the misses, its score on the same set goes up by itself. Check it on **a newly generated set**.

**Do not keep polishing on generated sets.** In the trial two rounds of fixes gained 2 messages in 100 on a fresh generated set and lost 3 in 60 on messages written separately (possibly chance, but no sign of a gain). Once the clearly worse candidates are gone, launch the simplest one left and improve it on real inputs.

### Free text

```bash
rubricless score reply.yaml reply.eval.jsonl anthropic:MODEL@v1.txt anthropic:MODEL@v2.txt
rubricless compare ANSWERS_1 ANSWERS_2     # score prints this command for you
```

The answers are files with `id`, `input` and `output`, so you can also make them yourself; `compare FILE_1 FILE_2 --report` checks that the two files match. Read a few lines first. If replies come with "Here is a draft" or notes around them, they cannot be sent as they are. Adding "output only the reply" to the prompt file and running again is quicker than judging 50 pairs.

`compare` shows two answers side by side without saying which candidate wrote them and asks only which is better. It helps to keep the principles next to you. A candidate with a fixed greeting can be recognised after a few pairs; judge the content, or let someone pick who has not seen the prompts. As with labels, compare on a newly generated set after fixing a prompt by its answers. You can stop at any time and the result stays valid. A 70:30 preference needs about 60 decided pairs, so if the default 50 messages end in "not known yet", make more with `generate --n 100 --out NEW_FILE`.

## 5. After launch: switch to real inputs

The generated set is temporary. Replace it once real inputs arrive, and write logs in the [log schema](../README.md#log-schema) from the first day. `pending` records are left out everywhere, so change them to `none` when you stop waiting for feedback, for example after a week.

**Labels**

```bash
rubricless label router.yaml logs.jsonl                     # a person labels a random 100
rubricless score router.yaml logs.jsonl ollama:qwen3:8b --gold runs/gold-ID.json
```

- Now you get accuracy with an interval, next to the logged output (the model in production).
- 100 labels only show large differences: candidates about 20 points behind were caught in 81–95% of draws. For smaller ones label more, or use [`Evaluator`](../README.md#usage-comparing-on-production-logs) on logs with feedback; the same gold file goes in as `gold_labels`.
- **After a small change to the production prompt**, `rubricless audit router.yaml logs.jsonl CANDIDATE` needs the fewest labels: it asks only where the answers differ and stops once the answer is known. Write how much the error rate may grow into `gate:` in the rubric file before you see any result ([example](../README.md#after-a-small-prompt-change)). Labels made with `label` go in with `--gold` and are not asked again. Models run 100 logs at a time and stop at the verdict too; `--n` is the most they will ever be asked (default 500); if that ends in `not known yet`, a larger one goes on from there. `PASS` means not worse by more than the limit, not better. It is about the average, so read the line below it that says **on which labels the candidate is wrong more often**. If a label must not be missed, such as security reports, give it a high cost in `gate.costs` from the start. To see how much better, label some with `label` and use `score --gold`. `audit` stands one wrong label in ten, but not one in five: if the task is confusing, let a second person label some with `label --by NAME` first and look at how often the two agree.
- Do not change `logs.jsonl` while labeling: if the inputs or the list of labels change, labeling starts over. A finished gold file stays usable.
- Do not let an LLM write the gold labels. In our test the model that wrote them gained 9 points.

**Free text**: put real messages in a file with `id` and `input` and repeat step 4.

The surest way is to serve both versions.

```bash
rubricless ab reply.yaml logs.jsonl prod-v3 prod-v4 --share 0.2     # prod-v4 got 20% of the requests
```

- Split **at the same time and at random**. Serving v3 this week and v4 the next gets no verdict.
- Log the version in `policy_version`, and `accepted`, `edit_distance` (0 to 1, the share that was changed; or `override` with `corrected_output`) and `discarded` in `signals`.
- If a person always sees the same version, log `actor_id` too; each person then counts once.
- Look whenever you like. A score gap of 0.1 needs about 1,000 records in both versions together.

## Agents that take several steps

**A choice the agent makes on the way**, such as picking a tool or handing over to a person, is a classification of its own. Log each one as a step in `trace`:

```json
{"decision": "choose_tool", "input": "what the agent saw at that moment", "output": "search_orders"}
```

Write a short rubric file for that choice and add `#name` to the log file; `label`, `score` and `audit` then work as usual.

```bash
rubricless audit choose_tool.yaml "logs.jsonl#choose_tool" ollama:qwen3:8b@v2.txt
```

A better step does not guarantee a better result overall. Check the whole with `ab`.

**Watch it after the switch.** Run this once a day; `--check` exits with 1 when something changed:

```bash
rubricless drift router.yaml logs.jsonl --since 2026-05-01 --check
```

It compares the logs since that date with the ones before: the feedback score, how often people corrected or dropped the output, and for labels how often each one is given. The second matters most where few people leave feedback: in [our trial](experiments/helpdesk-operations.md) (Korean) corrections went from about 3% to 13% and the check saw it after a few days, while the score alone hardly moved. With 2,000 logs before, about 500 new ones show a drop of 0.15 in the score; 0.05 takes thousands, and 300 new logs often miss a change that shows only in the label shares ([simulation](experiments/drift-simulation.md), Korean). **If you already know of a change, such as a new system, do not wait for an alarm:** put only those messages in a file and run `label` and `score` on it; the overall shares show it late. After fixing the prompt, run `audit` on a file with only the logs since that date to see whether it may ship. When the check fires, look at new inputs first: `label` a fresh draw and `score` again. Without `--since` it looks at the last seven days.

## When the rubric changes

| Changed | Do again |
| --- | --- |
| a label added, removed or renamed | from step 2; review the gold labels |
| the border in a label's description | generate the set again; review gold labels near that border |
| principles, `description` | generate the messages again; candidates without a prompt file are asked again automatically |

Keep the rubric file in git next to the prompts. Keep files with real inputs and `runs/` out of it.
