# AGENTS.md — tau2-loop

The source of truth for how this project is built and why. The quick reference and rules
that bite are at the end. `DESIGN.md` governs anything visual. The plan this was built to is
`.lavish/s00_tau2-loop-init-plan.html`; the findings page at the end of the
build is `.lavish/s01_build-findings.html`.

## 1 · What it is — a Claude policy agent on τ²-bench, and the loop that improves it

[τ²-bench](https://github.com/sierra-research/tau2-bench) (v1.0.1, pinned at
`2174a60` as the `vendor/tau2-bench` submodule) simulates a customer-support
conversation: a user simulator plays a scripted customer, the agent follows a
policy document and calls the domain's tools, and the evaluator scores the
final database, the actions taken, what was said, and (retail) an LLM judge's
reading of natural-language assertions. Four domains are scored here:
airline, retail, telecom, banking_knowledge. This project:

1. runs our agent (`agents/<domain>/vN/{system.md, helper.py}`, and since s09
   optionally `checks.py`, `memory.py`, `guidance.py`, on the model its
   `agent.yaml` names: Sonnet 5 on airline since v3 and banking since v1, Haiku 4.5 elsewhere)
   through tau2's own harness — orchestrator, tools, user simulator, evaluator
   all unmodified — with **every model call on the Claude subscription** via a
   sealed core over the Claude Agent SDK (`src/tau2_loop/llm/`), in-process or
   as a service the harness reaches over HTTP. One exception (s36, 25 Oct 2026, the
   person's call): an answering version with `backend: pydantic_ai` (telecom v3) makes
   its model call on DeepSeek's API through Pydantic AI (`llm/open_backend.py`); its
   customer, judge and every optimiser stay on the subscription;
2. scores it on our own committed split per domain, half the base set train and
   half test (`data/splits/`, seed 300, version 2), and keeps every run as a
   folder under `runs/`, indexed in the central MLflow (nmp-central-ai);
3. runs an **error loop per domain**: one optimiser session (Sonnet) reads
   every failed conversation and the ledger of earlier attempts, writes
   `agents/<domain>/v(N+1)/`, and a gate promotes it when it fixes at least one
   train task and breaks none, or when a one-sided exact test on the tasks that
   changed clears p < 0.05; the challenger then runs the test split once,
   promoted or held, and the champion-vs-challenger test comparison is recorded
   beside the verdict;
4. serves a read-only viewer (React + FastAPI) of the data, the architecture,
   the runs, the gate and the ledgers, deployable as a keyless demo image.

The build's goal is the working pipeline, not a score. There is no
leaderboard submission in this build (that is M6, a separate decision).

## 2 · Decisions, and the reasons

| Decision | Choice | Why |
|---|---|---|
| Split | our own, per domain, from tau2's public `base` set, seed 300, committed. v2: half train, half test, no reserve (airline 25/25, retail 57/57, telecom 57/57; banking 48/49, then 48/25 under its test cap), with v1's 20/20 kept inside it on the same sides. Banking is at v3 (3 Oct 2026): the 24 its cap held back are dealt, seed 300, 12 to train and 12 to test, so 60/37 with no reserve; no task changes side, and the v2 lists stay under `v2` (`TRAIN_FROM_RESERVE`, `splits.deal_reserve`). Telecom is at its own v3 (s27, 16 Oct 2026, the person's call): all 114 drawn afresh, seed 300, 74 train and 40 test, each symptom × persona group (from the task id) given its share of the 40 by largest remainder, so test holds 17/14/9 by symptom and 13/13/14 by persona; v1's sides are not kept, and the v1 and v2 lists stay under `v1` and `v2` as the cuts the three older telecom runs were played on (`STRATA`, `splits.deal_by_strata`) | nothing is held out upstream; tau2's train/test are fixed lists and banking has none; keeping v1's sides means no task that was ever test has been trained on (telecom's v3 gives that up: 8 of v1's train tasks are now test, 3 of them read by v1's optimiser) |
| Test cap (s09, superseded 3 Oct 2026) | banking's test was the first 25 of its split v2 test list (v1's 20, then 5 dealt), the other 24 held back (`TEST_CAP`); split v3 deals those 24 out, so the cap now only fixes which 25 stay test | 49 test conversations cost ~50 minutes a version; no run ever played a held-back task, so v3 could give 12 of them to train |
| Halves (s09, retired for the loop 3 Oct 2026) | banking's train is dealt into a read half and a gate half, seed 300 (24/24 on split v2; 30/30 on v3, each keeping its 24 and taking 6 of the 12 new train tasks), under `halves` in its split file (`HALVED_DOMAINS`); the optimiser read only read-half failures, the gate decided on the gate half, test stayed reported. The file keeps them; `splits.halves` returns none for a domain gated on test, so no domain is halved today | a gate on the tasks the optimiser read grades its own homework; this made it honest without spending the test or adding a conversation |
| Gate on test (3 Oct 2026) | banking (`GATE_ON_TEST`): the optimiser reads every failure of all 60 train tasks, the challenger runs train then test, and the gate compares its test run with the champion's on the same 37 tasks (`loop.run._score_challenger`); the test run cannot be skipped. The challenger's train run is still what a promotion records, so the next cycle reads its failures. What an optimiser later reads of a cycle is its moves on train (`read_fixed` / `read_broken`) and the gate's pass counts, never the gate's ids or reason; a test task a train task's notes name ("Adversarial variant of task_026") is written "a held-out task" (`optimiser._redact`). Sixty failures share the prompt's budgets (`TRANSCRIPT_BUDGET`, `SCENARIO_BUDGET`, `DIFF_BUDGET`, `MIN_SHARE` 1000): v1's 58 make a ~303K-character prompt | the person's call, after banking v2 went 2 → 17 of 60 on train with no task broken there, and 6 → 5 of 37 on test. Selecting on test spends it: across many cycles the champion's test score reads high, and nothing is held out behind it |
| Retrieval (s09, s13) | banking's retrieval is a version setting (`agent.yaml` `retrieval:`, 4 Oct 2026): a version without it runs tau2's `bm25_grep` (BM25 `KB_search` plus `grep`), as v1 and v2 do; v3 runs `alltools_minilm`, tau2's AllTools (BM25, dense, a read-only shell) with dense search on transcript-rag-agent's `all-MiniLM-L6-v2` on this machine, registered from `eval/retrieval.py` with tau2 untouched (`alltools_qwen3_0_6b` too). Recorded as `retrieval` in `run.json`; runs before the field ran `bm25`, which replay and rescore still use for them. Replaying the leaders' 240 train conversations each: BM25 scores identical (1,863 of 1,998 lists the same, the rest ties), MiniLM puts a required document in the top 10 for 79.1% of 1,777 dense queries against OpenAI's 80.4%, 7,732 of 7,961 shell commands name the same documents | the board's AllTools calls OpenAI embeddings, which the subscription cannot; a local model needs no key and no bill |
| Models | agent: `agent.yaml`'s model and effort (airline v3+: `claude-sonnet-5`, medium; elsewhere `claude-haiku-4-5`, medium); user simulator and NL judge: `claude-haiku-4-5`, medium; every effort is recorded in `run.json` | the only billing path is the subscription; a Claude judge makes retail's score `custom` relative to the board |
| Simulation rules (2 Oct 2026) | beyond tau2's own, recorded as `sim_rules` in `run.json` (`runner.SIM_RULES`); a run without it was made before them, and the loop reuses only runs with today's (`loop.run._covers`), so the champion is played again before its next gate. **The customer** is our subclass of tau2's (`eval/user.py`, registered as `tau2_loop_user_<domain>`): a `###STOP###` sent with words passes the words on, lets the agent take its whole turn, then ends the call with a lone `###STOP###` and no model call (a stop alone, `###TRANSFER###` and `###OUT-OF-SCOPE###` still end it at once). **Neither side takes the real date**: the customer's prompt ends with the world's time as tau2 gives it to the agent (airline 2024-05-15, telecom 2025-02-25, banking 2025-11-14; retail has none) and a note to ignore any other date; the agent's composed prompt ends with `compose.CLOCK_NOTE` (the Agent tab shows an older run's prompt without it, as it was sent). **A text turn that is not a customer's is sent back** (`tau2_loop/2`, 7 Oct 2026): `user.check_customer` withholds one that speaks as an AI or offers the agent help; writes a tool call, a tool result, the reply format or the agent's turn out as text; says it lacks a tool the agent gave it (banking: read through the customer's own `list_discoverable_user_tools`, no model call); or quotes an id it was never shown; the model is shown it with why and asked again, twice at most, and the turn records `raw_data.tau2_loop.customer_sent_back` (the Agent tab shows it). The customer is Sonnet since then (`runner.USER_MODEL`, the person's call), Haiku before; telecom's is Haiku 5.5 at high since s27 (16 Oct 2026, the person's call, `runner.DOMAIN_CUSTOMER`), and `runner.customer(domain)` is every default | tau2 ended airline task 19 on "Yes, go ahead and cancel. ###STOP###" before the cancel gold expects (v1, v3, v6 train; 6 conversations in all); the Claude CLI tells every session the real date in a system reminder, and nothing switches it off but `--bare`, which drops the subscription login: v5's customer called its trip "today, September 28th", v0 agents told customers "it's currently September 2026", and a banking v1 agent ruled a promotion over because "today's date is September 30, 2026"; a Sonnet customer answered the greeting "I'm Claude, an AI assistant" and lost banking task_016 under v7 (3 conversations in all), and Haiku customers wrote calls out as text in 85 conversations, so no tool ran (v4 lost task_018, 019 and 022 on train, and one test task) |
| Banking's base (3 Oct 2026) | v1 (v0's prompt on Sonnet 5) is banking's champion on its own runs of split v2 under today's simulation rules: train 2/48 `20261002T143917Z`, test 3/25 `20261002T160930Z`; v0 is retired, its folder, run and champion record deleted (git history keeps them). Split v3 (60/37) followed the same day, and v1's runs were extended to it rather than replayed (`make extend`, `runner.extend_run`): only the 12 train and 12 test tasks v3 added were played, each joined to v1's run into one run of the split that names both (`composed_of`), refused unless the version's bytes, the rules, the retrieval and every task's side are unchanged; offline rescore agrees on all 60 and 37. v1 is champion on train 2/60 `20261002T235638Z` (a re-baseline), test 6/37 `20261003T003126Z`; with no v0, a plain `make eval` and `make baselines` run the oldest version left, v1 (`versions.base_version`), and a fork's lineage stops at a source whose folder is gone | the person's call: one train/test set for every banking experiment (60/37 from v2 on), and v0's only run was Haiku on the 20-task cut |
| Banking's champion (5 Oct 2026) | v4, promoted by the gate (cycle 3, kind `optimised`): `make optimise` wrote it from v3 under banking's s14 guide in routing mode (`system.md`, `helper.py`, `checks.py` with `check_write` and `check_reply`, `memory.py`, `guidance.py`), on Sonnet at high effort with `parallel_calls: true`. Test 6 → 14 of 37 (fixed 8, broke 0, p = 0.004), train 12 → 29 of 60 (`20261004T222002Z`, test `20261004T113341Z`). The leaders on the same tasks: train 47% and 55%, test 51% and 55%. Retrieval against them (s14 scorecard): documents read 88% (88–93%), tool names seen 99%, calls a turn 1.61, look-ups 16 a conversation (24–25) | it beat v3 on both splits, significantly on test; the remaining gap to the leaders is search volume |
| Banking's champion (4 Oct 2026) | v3, promoted by the person's call (`make promote … KIND="tool change"`): v1's `system.md` byte for byte with `retrieval: alltools_minilm`, `tool_mode: native` and `identity_note: true`. Banking cycle 2 (`make challenge`) held it on test, 6 → 6 (fixed `task_017`, `task_057`; broke `task_012`, `task_014`; p = 0.688), with train 2/60 → 12/60 `20261004T023602Z` and test `20261004T023605Z`. A held fork (model swap or tool change) is never offered to the optimiser as a held challenger to reuse (`optimiser.FORK_KINDS`) | a harness with none of v1's defects (0 slipped calls, 0 account-email calls, 0 bare tool calls on both splits) at the same test score is the better base to improve: the person's call |
| Model swap | `tau2loop fork` copies a version's two surfaces with a new `agent.yaml`; it is evaluated once and promoted by hand (`KIND="model swap"`), or gated against the champion by `make challenge` (a ledger cycle with `kind: model swap` and no optimiser); its `diagnosis.json` names `forked_from`, and the optimiser follows that lineage to the held challengers | the optimiser may not change `agent.yaml`, so a model change is not a loop cycle |
| Ringfence | `llm/core.py` imports the SDK, `prompting.py` and the standard library only; the SDK child runs with no tools, no MCP, no settings, a temp working directory and an allow-listed environment (the SDK merges `options.env` over the parent's, so every other name is passed blank); `llm/service.py` serves it as `POST /v1/chat/completions` with a bearer token; `Dockerfile.agent` ships those three files; `AGENT_SERVICE_URL` routes a run's agent to it | the agent must depend on nothing but its prompt, its tool schemas and the SDK, and run here or in the cloud unchanged |
| Gate | pair by task; a task's score is its pass fraction over trials; promote on fixed ≥ 1 and broke 0 (dominance), or on a one-sided exact sign test p < 0.05 (McNemar at one trial); runs over different tasks or trials are refused | the rule the loop's owner set; pairing trial k with trial k would treat independent samples as pairs |
| Optimiser | `claude-opus-5-5`, effort medium (`OPTIMISER=`; `claude-sonnet-5` to airline cycle 3). `MODE=classic`: one session per cycle, may write `system.md` and `helper.py`. `MODE=routing` (s09): a read-only diagnosis session names each failure's root cause and surfaces, then a writing session may change only those, among five. Both are fenced (`loop/guards.py`): they read the policy and tools from a copy in the version folder and never `runs/`, `data/`, `loop/` or `vendor/`. Each failure they read carries what tau2 graded, rebuilt by the harness (`optimiser.diff_block`, `eval/replay.py`): the database difference (each record a missed write, a wrong write or wrong arguments, with before / the agent left / gold expects) and the expected actions against the agent's calls (a missing write's nearest call and the argument that differs, every unexpected write); each diagnosis names its `graded_difference`. Beside the failures they read the champion's record (`optimiser.champion_record`): every train run of the champion's bytes and of every challenger the ledger scored against it, task by task, so a fix or a break counts only against every run of the champion (one trial per task: v3 flipped on 5 of 25 between its own two runs), with each challenger's change log and the conversations it broke; the diagnosis names what it `carried_forward` and `dropped`, and the ledger keeps both | must read ~20 transcripts and the policy in one context; `data/tasks` holds the test split's expected actions, which the optimiser was pointed at before s09 |
| Optimiser profiles (s13 §5, 4 Oct 2026) | each dataset's optimiser is `optimisers/<domain>/`, read before every cycle (`loop/profiles.py`): `profile.yaml` (model, effort, mode, `max_turns`, `transcript_budget` / `scenario_budget` / `diff_budget`, and the `surfaces` each mode may edit), `guide.md` (the dataset's own lessons, appended to the shared prompts under "# This dataset's lessons" only when non-empty) and an optional `guards.py` (`check(files, champion) -> list[str]`, run beside `loop/guards.py`'s, as read when the cycle began; a violation, or a guard that cannot run, rejects the cycle). A missing file or key is today's value: airline, retail and telecom are today's optimiser (Opus, medium, classic, 120 turns, 60,000 / 60,000 / 90,000) with an empty guide, and `tests/test_profiles.py` pins their prompts byte for byte. Banking's is tuned since s14 (4 Oct 2026): `mode: routing` and eight lessons in its `guide.md` from s14's diagnosis and the leaderboard (search depth, checkable rules in code, v2's helper, cite the knowledge base). `OPTIMISER=` and `MODE=` on `make loop` (`OPTIMISER=` on `make ab`) override a profile for one run. Every cycle's ledger entry records `optimiser_profile`: domain, fingerprint (sha256 of the files present), the profile's settings, `tuned`, and `overrides` (shape in `loop/ledger.py`). The harness reads the profile and passes the guide; the session is never pointed at `optimisers/`, and a change there rejects the cycle (`optimiser.GUARDED`) | one prompt and one set of budgets fit no dataset well (banking's optimiser reads 60 failures, airline's a handful); a profile tunes one dataset's optimiser without moving another's prompt, and the fingerprint tells a better optimiser from a better prompt |
| Code surfaces (s09) | `checks.py` (a write is blocked once with a fix-it message, then its retry goes through), `memory.py` (facts from each tool result, one conversation only), `guidance.py` (a reminder on that call's system prompt, never in the transcript); standard-library imports only; no customer id, name or email from any task; a routing `system.md` grows at most 1,500 characters | write-time checks and per-turn guidance moved published airline agents more than prompt text (`.lavish/s08`); code is checked every turn, a prompt rule competes with every other |
| Tool calls | a version setting (s13 milestone 2, 4 Oct 2026): `tool_mode: json`, a JSON reply contract in the prompt parsed back into `tool_calls` (every version before v3), or `native`: the core offers the tools as stubs on an in-process MCP server and a PreToolUse hook defers every call (`permissionDecision: "defer"`), so the model's calls come back to tau2 unrun, and a locked discoverable tool cannot be called by its bare name (`llm/core.py`). The CLI streams each block of a reply as its own message under one `message_id`; until s14 the core kept the first call only, so v3 made one call a turn (1,303 of 1,303 tool turns, against the leaders' 1.6 and 2.1). `parallel_calls: true` keeps every call of the reply (`core.NATIVE_PARALLEL`). Earlier turns still travel as transcript blocks; the customer and the judge stay on the contract | the contract slipped (v1: 138 of 1,017 replies were calls written as text; v2: 562 of 1,690, `eval/health.py`); the leaders all call tools natively |
| `make optimise` (s14, 4 Oct 2026) | one optimiser session from `FROM=` (default the champion) on its train failures, writing the next version and scoring nothing (`loop/run.py` `run_optimise`); `EFFORT=`, `MODEL=`, `PARALLEL_CALLS=true` give it agent settings the harness writes and freezes before the session (`run_optimiser(settings=)`, recorded as `agent_yaml` in `diagnosis.json`). `make eval` plays it; `make challenge` gates it, its ledger entry carrying the session's diagnosis (kind `optimised`). The optimiser's `.context/` now holds the policy its source's run had (the retrieval variant's, not the extract's `bm25_grep` text), banking's 698 documents (`kb/`), and each failure's required documents; `.lavish/` is fenced. `checks.py` may define `check_reply(text, state)`: a text reply refused once, the model writing again (`factory.REPLY_BLOCKED`) | banking v4 needed agent settings the loop's frozen `agent.yaml` could not give, a 20-task check before any gate, and an optimiser that can read the documents its rules come from |
| Prompt cache (s10) | the history goes to the SDK as one text block per turn (`build_blocks`), with one `cache_control` mark (ttl 1h) on the last block only; nothing closes the transcript, so each call's blocks are the start of the next call's; cache read and write counts reach tau2's usage in-process and through the service | the Claude CLI already spends 3 of the API's 4 marks, and a second mark returned a 400; one text block changed every call and was written afresh (`.lavish/s10_banking-token-audit.html`) |
| Sampling | the CLI default; tau2's `temperature: 0.0` does not apply | the SDK exposes no temperature; recorded as `sampling: cli-default` on every run |
| Trials | one per cycle for the gate (`TRIALS=` on `make loop` for more); `pass^k` over trials when `TRIALS>1` | one trial keeps a cycle inside a subscription window; the board's ≥4 trials is a submission requirement, not a loop one |
| Tracking | MLflow 3 on the central platform (`nmp-central-ai`, http://localhost:5000; `MLFLOW_TRACKING_URI` overrides); `loop/<domain>/registry.json` is the truth | one server for the portfolio (DABStep-loop logs to the same one, experiment `dabstep-loop`); the run folder is the record, MLflow the index; the old sqlite store under `.mlflow/` is an archive |
| Billing | `require_live()` refuses a key alongside `BILLING=subscription`, scrubs a key tau2's dotenv search injects from `~/.env`, blanks the key in the SDK child; the service image sets `BILLING=subscription` and logs in with `CLAUDE_CODE_OAUTH_TOKEN`. s36: a `backend: pydantic_ai` agent reads `DEEPSEEK_API_KEY` from the environment or `~/.env` at call time (never into `os.environ`, `llm_args` or a run file), `subscription_env()` blanks it for any session with Bash, a run's `--cap` stops its DeepSeek calls (the rest unscored), and the run's `billing` tag reads `agent:deepseek-api,customer:subscription` | tau2's `utils.py` calls `load_dotenv()` with a directory search on import |
| Deploy | DABStep-loop's pattern: ECR + App Runner, OIDC role, `workflow_run` after CI, `DEMO_MODE=1` in the Dockerfile | keyless by construction |
| Frontend | React 18 + Vite + TS, plain CSS on `tokens.css` from DESIGN.md | the Field Guide brief; no Tailwind/DaisyUI |
| Judge checkpoints (s11, 2026-10-02) | the judge is called only when the agent issues a write or a transfer, before it runs; never on a text reply. J0 keeps every checkpoint (golden answers are keyed by position) and marks writes and transfers `judged` (`labels.JUDGED_KINDS`): 181 calls in 174 messages, 118 of 165 conversations. `live` still marks what the retired plan judge (j1–j3) reviewed, so its replays score as they did | a call that changes something is where a wrong direction costs; a text reply can be rewritten. Every write and transfer already had a golden answer, so the set needed no new annotation |
| Passed rule (s11, 2026-10-02) | a passed conversation is confirmed by the grader: every write and transfer in it is golden `allow` (`review.effective_verdicts`), it never enters the review queue, and `make judge-gold` writes its record by rule with no model call (`gold.passed_record`). A person confirms each failed one in Evals with a tick: an agree at every call, or one on the conversation as a whole (`#-1`) when it has no write or transfer; unticking writes `withdraw` and keeps any correction | tau2's database check is the authority on a pass, so a person reviewing 129 of them adds nothing. The annotator had blocked a write in 3 passing task-25 runs (a booking the API rejected); the grader overrules it. What needs a person is whether the judge could stop each failure at its first wrong call |
| Judge data (s11, 2026-10-02) | the LLM judge learns from optimised answering agents only: v1 onwards, never v0 (`labels.UNOPTIMISED`). v0's runs stay in `runs/` and on the leaderboard, but never enter the J0 labels, the J1 golden answers, a J2 replay's score or the J3 loop. Folds stay as cycle 1 dealt them (`labels.PINNED_FOLDS`) | v0, the hand-written baseline, fails in ways no optimised agent does (it tells a user it cannot see their payment methods without calling `get_user_details`); a golden set built on it teaches the judge about hallucinations, not about the agent it will guard. Pinned folds keep every task the optimiser read out of the gate half |
| Judge data closed (s11, 2026-10-03) | the judge's data is closed at the runs its committed labels hold (`labels.CLOSED_AT`): a run scored later, of any agent or domain, never joins the labels, golden answers, replays, the judge loop, the pending queue or Evals | the person's call: new runs (airline v3/v7 re-runs, banking) stay out rather than join the golden-answer queue; the committed counts stay what the golden answers were made on |

**Platform migration (2026-09-21).** Tracking moved from this repo's own MLflow (`make mlflow-up`, sqlite
under `.mlflow/`, `:5601`) to the portfolio's central server in `../nmp-central-ai` (experiment `tau2-loop`,
`http://localhost:5000`; `MLFLOW_TRACKING_URI` overrides). The
only coupling is that env var — nothing here imports the platform. Old runs stay in `.mlflow/` as a read-only
archive (platform decision D2; set `MLFLOW_TRACKING_URI=sqlite:///.mlflow/mlflow.db` to read them, never to
log). The platform's `registry/projects.yaml` lists this project and `make -C ../nmp-central-ai check
ARGS="--only P3"` re-logs one committed run as proof; run `make snapshot` only after real runs have been
re-logged, or it will overwrite `loop/mlflow_snapshot.json` with an empty index. Contract:
`../nmp-central-ai/PLATFORM.md`; receipt: `../nmp-central-ai/ai_specs/s01_m0_m1_build_receipt.md`.

## 3 · Layout

```
vendor/tau2-bench/        τ³-bench at 2174a60 (submodule): harness, domains, data/tau2/, evaluator
data/splits/<domain>.json train / test ids (v2: half each), seed 300, base_n, v1's 20 / 20   committed
data/tasks/<domain>.json  every base task (tau2's dump), policy, tool list       committed, for the viewer
data/index/leaderboard.json  τ²-bench's published submissions, ingested from the submodule   committed
agents/<domain>/vN/       system.md ({policy} slot) · helper.py (hooks) · checks.py · memory.py · guidance.py
                          (s09 code surfaces, each optional) · agent.yaml (frozen) · diagnosis.json
runs/<ts>_<domain>_<vN>_<split>/  run.json · results.jsonl · traces/<task>.json · tau2_results.json · agent/
loop/<domain>/            ledger.jsonl · registry.json;  loop/mlflow_snapshot.json for the demo
data/judge/<domain>*      s11 tool judge: J0 labels (<domain>.json) · golden answers (_gold.jsonl) · probe.json
judges/<domain>/plan/jN/  the plan judge: judge.md (rubric; J3 edits only its numbered lessons) · judge.yaml
                          (model, effort, threshold) · changes.json (the optimiser's record);  ledger.jsonl · registry.json
judge_runs/<ts>_<domain>_<jN>_train/  a judge replay: run.json · verdicts.jsonl · summary.json (immutable)
rag_agents/<domain>/rN/  workflow_rag (banking's second agent): rag_agent.md · rag_agent.yaml (frozen); r2 adds
                          merge.md (s20: seeded with r1's library, each question merged in, never replaced);
                          r3 adds decide.md (s21: several workers at once, each locking the jobs it writes);
                          r4 is r3 at less cost (8 Oct): write turns keep the tools, merges may be edits;
                          rag_agent_runs/ its train-question sessions, live_runs/ live demo conversations (immutable)
rag_library/<domain>/rN/  a concurrent version's library (s21): commits.jsonl (append-only, kept) · versions/ ·
                          seed.json (pinned); locks.json is runtime only (git-ignored)
src/tau2_loop/
  config.py               paths, Settings (boots keyless), DOMAINS, split seed
  llm/                    core (sealed: models, billing check, env allow-list, one SDK answer) · prompting (contract) · open_backend (s36: Pydantic AI, DeepSeek)
                          service (POST /v1/chat/completions over core) · sdk_provider (litellm CustomLLM → core)
                          __init__ (the harness's side: prefix, dotenv scrub, the optimiser's env, redaction)
  agent/                  versions (per domain, fingerprint) · factory (LoopAgent, registered as "tau2_loop")
  data/                   splits (cut, extract, read) · leaderboard (ingest the published board) · pg (central Postgres)
  eval/                   live (a train task played live on the Agent tab) · runner (tau2 run_tasks → run folder) · results · profile (the cost distribution)
                          compare (the gate: pass fractions, sign test) · rescore (offline replay) · review
  loop/                   run (cycle, challenge) · optimiser (Opus session, hooks) · ledger
                          history (every version per domain: how made, the gate's runs, the reigns)
  tooljudge/              s11: labels (J0) · gold, review (J1 golden answers, a person's checks) · prompt, core,
                          replay (J2: a judge version on every train checkpoint, scored) · loop (J3: lessons
                          from the read half, gated on the gate half) · view · tracking (experiment tau2-loop/judge)
  tracking/               registry · mlflow_log (runs, required tags, preflight) · tracing (a trace per
                          conversation) · prompts (the prompt registry) · snapshot · gate (CI)
  workflows/              workflow_rag: rag_agent (sessions; r2's merge, r3's merge under locks) · library
                          (find_workflow lookup, seed, aliases) · store (s21: locks, leases, commits) · edits
                          (r4: a merge as edits on one job's newest version) · rubric
                          (s20: D1–D8 without a model, the merge gate) · golden (RULES)
  serving/app.py          FastAPI + SPA; one write route (POST /api/review/…)
infra/roles.sql           schema tau2_loop on the central Postgres: review · submission (app state only)
frontend/                 Vite + React; routes.tsx is the address table, lib/url.ts the grammar,
                          lib/ui.tsx the shared pieces; src/tokens.css per DESIGN.md §5;
                          scripts/design_lint.mjs; routes.test.tsx (vitest) drives every address
Dockerfile.agent          the agent service image: core.py, prompting.py, service.py on the SDK + FastAPI
.github/workflows/        ci.yml · deploy-aws.yml
```

## 4 · Commands

```
make setup                submodule + uv sync + npm ci
make splits               cut the splits and task extracts (only when the seed or the cut's version changes)
make fork DOMAIN=… MODEL=sonnet [EFFORT=…]   a model-swap version from the champion's surfaces
make challenge DOMAIN=… AGENT=vN [TRIALS=1] [NO_TEST=1]   that version vs the champion on train through
                          the loop's own gate, ledger entry and test report, with no optimiser; runs of
                          its exact bytes are reused (`run_challenge` and `run_cycle` share `_score_challenger`)
make agent-service        the agent service container on 127.0.0.1:8091 (AGENT_PORT=); then
                          AGENT_SERVICE_URL=http://127.0.0.1:8091 make eval … routes the agent to it
make platform-up          central MLflow (make -C ../nmp-central-ai up) → http://localhost:5000
make platform-status      preflight: is the central MLflow up? (smoke/eval/loop run it first)
make smoke [AGENT=v0]     a mock-domain version: proves the adapter on all three roles
make eval DOMAIN=airline AGENT=v0 SPLIT=train [TRIALS=1] [CONCURRENCY=3]
make baselines            v0 on train for all four domains
make promote RUN=<run> [KIND="model swap"]    make register RUN=<run>
make loop DOMAIN=airline CYCLES=1 [TRIALS=1] [MODE=classic|routing]   eval → optimiser → challenger → gate → test → ledger
make ab DOMAIN=banking_knowledge   two challengers from the champion on the same failures, the classic and the
                          routing optimiser; both gated and tested; at most one crowned (s09 §6)
make ledger DOMAIN=…      make snapshot
make gate                 CI gate: champions re-score offline to their registry entries
make judge-labels · judge-gold · judge-gold-freeze   s11 J0–J1: label train checkpoints from gold; golden answers
make judge-replay DOMAIN=airline JUDGE=j1   s11 J2: a judge version on every train checkpoint → judge_runs/
make judge-loop DOMAIN=airline CYCLES=1     s11 J3: an Opus session adds lessons from the read half's
                          disagreements; the challenger is replayed and gated, paired by conversation, on the gate half
make leaderboard          ingest τ²-bench's published submissions → data/index/leaderboard.json
make db-migrate           apply infra/roles.sql to the central Postgres (database `tau2`, idempotent)
make db-smoke             zero-LLM proof this project can reach its database
make dev                  API on :8081; `cd frontend && npm run dev` for the UI on :5174
make viewer               build the frontend and serve it from the API
make demo-up              build + run the demo image locally
make test · make lint
```

## 4b · The viewer — eight tabs, DataAgentBench's slots (plan s04)

| tab | address | what it answers |
|---|---|---|
| Overview | `/` | where each domain stands |
| Evals | `/evals/<domain>/<task>` · `/evals/<domain>/judge` | a dataset's eval set: for the answering agent, every task and its answer key; for the LLM judge, every conversation it is scored on, in task order, with the first call to block and a tick per failed one (passes are ticked by the grader); a row opens the whole conversation with the judge's bar after each write and transfer, to agree with or correct; newer runs not yet in the set are named with the commands that add them (s11) |
| Rubric | `/rubric` | how τ² decides a conversation passed, and which check failed |
| Leaderboard | `/leaderboard` | who else has tried, and why we are not comparable yet |
| Runs | `/runs/<run>[?vs=<run>]` · `/runs/<run>/<task>/t<n>` | who holds each domain and how the title moved; what we ran, what it cost, and the gate against another run; a conversation's trace, each voice in its own colour (the answering agent in `--agent` blue, the simulated customer in `--user` sand, tool results on white), and for a DB failure every field where the final database differs from gold's |
| Optimise | `/optimise/<domain>/<version>` | every version of a domain played on all of train and test (the rest are logged in `loop/<domain>/versions.md`); a round: diagnose → propose → outcome; every cycle across the domains |
| Agent | `/agent/<domain>/<version>?run=&trial=&node=&step=` | one conversation drawn as the agent in its harness; each node's inputs and outputs; a tool playground (plan s05) |
| Review | `/review/<run>/<task>/t<n>` | what a person thought of what the judge scored (writes) |

Under the tabs, the scope bar (`frontend/src/lib/scope.tsx`, s11) sets the dataset, the agent and
the experiment. The agent is either the answering agent, which talks to the customer and calls the
tools, or the LLM judge (s11), which reviews its writes and transfers. Evals, Runs, Optimise,
Agent and Review each have a view for both (`/evals/<d>/judge`, `/runs?agent=judge`,
`/optimise/<d>/judge`, `/agent/<d>/judge`, `/review/golden/<d>`). The experiment is a version of
the answering agent (`?exp=v6`, the `<agent>` in a run id), default all: it filters what that
version produced (its runs and their MLflow rows, the rounds that made or defended it, the version
the Agent tab opens, its conversations in Review and in the judge's Evals and golden answers), and
is hidden where it filters nothing (the answering agent's tasks, the judge's replays, loop and
versions). The task (`?task=39`; the path on the answering agent's Evals) narrows each tab to
one task: its card in Evals, its conversation in every run in scope on Runs
(`GET /api/domains/<d>/conversations?task=`), a run's rows, Review, the run the Agent tab
opens, and the judge's Evals and golden answers. The bar reads its values back from those
addresses and remembers them, so the experiment and the task carry from tab to tab until set
back to all; a new dataset clears the task.

The grammar is `frontend/src/lib/url.ts`: one id per thing, the path names the
subject, the query holds the lens, and a detail opens inside its list. Every
address published before it redirects — `routes.test.tsx` asserts each one.

The Runs and Optimise figures (`lib/versions.tsx`, after DataAgentBench's) read one
route, `GET /api/versions`, built by `loop/history.py` from the version folders, the
ledger, the registry and the run folders. A version's train number is the run the gate
read (the ledger's challenger run, else its latest promotion); its test number is the
ledger's test run, else its newest test run on the same cut. Runs draws each domain's
champion and newest challenger, then the champions over the versions (a re-baseline is a
second point in one column); Optimise draws the chosen domain's versions, train and test
with the champion each faced, and every cycle in every domain as champion against
challenger. No line joins numbers from two different cuts. Optimise draws only a version that is
`full`: a train run of a whole split side (the run has a cut; one played with `TASKS=` has none)
and a test run of one when it has a test number (12 Oct 2026, the person's call). The rest, each a
check of one change on part of a split or a version never played, are how the optimisation went
between the drawn ones: `make versions-log DOMAIN=` writes them, in build order, into
`loop/<domain>/versions.md` with what made each, why (`history._why`), what it played and its runs,
and `tests/test_versions_log.py` fails when banking's log is missing a version the tab leaves off.

The Agent tab (`lib/agentgraph.tsx`) reads three routes. `GET /api/runs/<run>/<task>/t<n>`
returns every message whole (ids pair a result with its call), the task spec, and the
domain's tools typed read/write from `data/tasks/<domain>.json` (the extract carries
tau2's own `tool_type`, and telecom's and banking's customer-side tools). `GET
/api/runs/<run>/agent` serves the run's own agent snapshot, with the prompt composed by
`agent/compose.py`, the one function `LoopAgent.system_prompt()` also calls. `POST
/api/runs/<run>/<task>/t<n>/tool` is the playground: `eval/replay.py` rebuilds tau2's
environment at a message (`set_state`, as the evaluator does) and runs one call in it.
It writes nothing and calls no model; it needs tau2, so the demo image answers 503.
`GET /api/runs/<run>/<task>/t<n>/db` rebuilds both sides of the DB check the same way
(`replay.db_diff`): every field where the final database differs from gold's, with its value
before the conversation, and the agent's calls and the expected actions that changed each
record, so a missed write, a wrong write and a wrong argument read apart.
`/agent` alone reopens the last view in the browser tab, else a champion's first failure.

With the scope bar on workflow_rag (`/agent/<d>/workflow_rag`, `pages/WorkflowAgent.tsx`) the
tab draws an rN the way it draws a vN (`lib/ragarch.tsx`): pick a version (`?version=`) and its
figure comes from its folder alone (what a session reads, its prompts one per turn, model, tool
calls, turn caps and merge, the read-only tools it calls, the merge gate, its library and the
answering versions that read it), each layer that differs from its parent marked; a panel opens
the part picked (`?node=`), and every rN sits side by side. The parent is `based_on` in
`changes.json` (r5 on), else the seed; the seed is marked only when a version does not start from
its parent's library. The session list is that version's, and an open session fills the figure
with its counts. `GET /api/workflows/<d>/rag` (`rag_agent.describe`) carries each prompt's sha and
size, the decide and merge prompts, and the library's size.

## 5 · The loop, precisely

1. `run_cycle` loads the domain's registry champion; reuses its train run
   when the fingerprint matches and the run covers the split's current train
   ids at the cycle's trials, else evaluates it (and promotes that run: as the
   first champion when the registry was empty, as a `re-baseline` when the
   same bytes had a run on an older cut).
2. Failures = `correct is False or error`, on all of train (on the read half
   where train is halved; none is today). None → ledger `nothing to fix`.
3. `run_optimiser` copies the champion to `agents/<domain>/v(N+1)/`, writes
   the policy and tools to its `.context/`, builds the prompt (the surfaces; per
   failure the scenario, relevant policy clauses, expected actions, which
   reward components failed and a condensed transcript; `render_history()` of
   the ledger incl. per-task prior attempts, with only read-half ids where
   train is halved) and runs `ClaudeSDKClient` sessions with
   Read/Write/Edit/Bash/Glob/Grep: one (`classic`), or a diagnosis then a
   writer (`routing`). `PreToolUse` hooks deny a write to any file the
   session was not given, a read of a fenced folder or an A/B partner's, and
   any Bash that runs a simulation or a model; a checksum of the guarded paths
   is compared before and after; `agent.yaml` must be byte-identical;
   `diagnosis.json` must exist; the package guards (imports, customer data,
   the routing budget) reject the cycle before the challenger runs.
4. The ledger entry is appended **before** the challenger runs (verdict
   `pending`), then `update_entry` fills `outcome` after `compare()`.
5. Promote → registry champion; hold → registry challenger. Either way the
   challenger then runs the test split once, and the champion's test run on
   the same tasks (reused, or run once) is compared with it: `test_compare`
   in the outcome — passes, fixed, broke, p — reported, never used by the
   gate. Where the domain gates on test (banking), both test runs come before
   step 4's `compare()`, which is that comparison (`test_compare.gated`).
   The version folder and its runs stay in the repo.

## 6 · The helper contract, and the code surfaces

`helper.py` is optional and may define any of: `on_tool_call(name, arguments)
-> (name, arguments)` (normalise arguments before the harness executes a
tool), `on_reply(text) -> text` (post-process a message to the user),
`extra_context(policy) -> str` (appended to the system prompt). A helper that
fails to import or raises is ignored for that turn; it can never break a
conversation, only shape it.

Since s09 three more files, each optional, each one hook (`agent/factory.py`):

- `memory.py` `remember(state, name, arguments, result)` after every tool
  result (with the call's name and arguments) and user message (`name ==
  "user"`); `state` is a dict that starts empty in each conversation.
- `guidance.py` `guidance(state, trigger) -> str | None` before every model
  call (`trigger` is `user` or `tool`); the reminder, cut to 600 characters,
  rides on that call as a system message, which the provider folds into the
  call's system prompt, so the transcript never holds it.
- `checks.py` `check_write(name, arguments, state) -> str | None` on each call
  to a tool tau2 types `write`; a string blocks the reply once: the model reads
  it as those calls' results and replies again, and that reply goes through.

What they did is kept on the reply as `raw_data["tau2_loop"]` and shown on the
Agent tab. A version without them has the fingerprint it always had.

## 7 · Conventions

- `uv` for everything Python; Ruff (line 100); mypy strict; pytest offline only.
- Models are named in `llm/core.py` and nowhere else.
- Never commit `.env`, keys, `.mlflow/`, `workspace/`. Never add `.lavish/`
  to `.gitignore`.
- A number on a page has its denominator; a figure has a committed source.
- Run folders are immutable once scored. Fix the code and re-run.
- Commit messages: imperative subject, a body that says why.

## 8 · Prerequisites that sit with the author

- `claude login` (subscription) for any live run.
- One-off `terraform apply` in `infra/terraform/bootstrap` with admin
  credentials before the first deploy; then `DEPLOY_ROLE_ARN` in
  `deploy-aws.yml` matches its output.

## Quick reference

- `make smoke` · `make eval DOMAIN=airline` · `make loop DOMAIN=airline CYCLES=1`
- `make dev` + `cd frontend && npm run dev` (UI on :5174) · `make viewer`
- `uv run pytest -q` · `make lint` · `make gate`
- MLflow: central (`make platform-up` → `make -C ../nmp-central-ai up`) → http://localhost:5000; `MLFLOW_TRACKING_URI` overrides

## Rules

- **Billing.** Every model call runs on the subscription through the Claude Agent
  SDK. `.env` has `BILLING=subscription` and no `ANTHROPIC_API_KEY`;
  `llm.require_live()` refuses to start otherwise and scrubs a key that tau2's
  `load_dotenv()` search pulls from `~/.env`. The demo image has `DEMO_MODE=1`
  baked in and cannot call a model. **One exception** (s36, 25 Oct 2026, the person's
  call): an answering version with `backend: pydantic_ai` (telecom v3) calls DeepSeek's
  API through Pydantic AI (`llm/open_backend.py`) with `DEEPSEEK_API_KEY` from `~/.env`,
  read at call time and never written to a run file; its customer, judge, the optimiser
  and workflow_rag stay on the subscription, and `check_billing()` still runs first.
  Every agent turn's reasoning is kept word for word in `raw_data`
  (`choices[0].message.reasoning_content`) and the run's `trajectories.jsonl.gz`.
- **tau2 is a pinned, unmodified submodule.** Never edit `vendor/tau2-bench`;
  route a change through our own code (`sdk_provider`, `factory`, `runner`).
- **Neither side may know the real date, and the customer is ours.** The Claude
  CLI tells every session today's date; the customer (`eval/user.py`, a subclass
  of tau2's) is told the world's time and to ignore it, the agent's prompt ends
  with `compose.CLOCK_NOTE`. The customer also holds a stop sent with words until
  the agent's turn, and (s18, `tau2_loop/2`, 7 Oct 2026) a text turn of its that
  speaks as an AI, writes a call out as text, denies a tool the agent gave it (read
  from the environment) or quotes an id it was never shown is withheld and asked
  again, twice at most (`user.check_customer`, deterministic). The customer is
  Sonnet since s18 (`runner.USER_MODEL`, the person's call; Haiku before). Runs
  record `sim_rules` and the customer; the loop never compares runs across either,
  so bump `runner.SIM_RULES` when these rules change. Every run before /2 (v4's and
  v7's included) is re-played before a gate.
- **Banking's champion is v30** (27 Oct 2026, the person's call, a `tool change`, s38–s39): v27
  (v26's prompt and workflow tools with the steps view, on `claude-sonnet-5-5` at medium) reading
  workflow_rag r20's library (the merge bench's option D2 as the merge). Played fresh on all 97 with
  a Sonnet 5.5 customer at medium and a Haiku 5.5 judge (`USER_MODEL=claude-sonnet-5-5`,
  `JUDGE_MODEL=claude-haiku-5-5`): train 49 of 60 (`20261026T114201Z`), test 24 of 37
  (`20261026T122326Z`) against v8's 8 Oct 38 and 21. The gate's one-sided McNemar clears train
  (fixed 12, broke 1, p = 0.002) but not test (fixed 7, broke 4, p = 0.27), and banking's gate reads
  test, so the person promoted it by hand. Not like for like: v8 was not re-played (the person's
  call), and its runs had Sonnet 5 as both agent and customer. The loop reuses a run only when its
  customer is banking's default (`runner.USER_MODEL`, Sonnet 5 at medium; `loop.run._covers`), so
  `make loop` or `make challenge` re-plays v30 before it compares. The 24 failures (gold 9, rounding 3,
  library steps 9, customer 2, agent 1): `.lavish/s39_full-score-results.html`. v8 before it (9 Oct
  2026, the person's call, a `tool change`): v7 reading workflow_rag r3; test 14 → 21 of 37 against
  v4 (fixed 9, broke 2, p = 0.033), train 38 of 60 (`20261008T134442Z`, test `20261008T134445Z`),
  promoted without re-playing v4 under `tau2_loop/2`. v4 before that (5 Oct 2026, promoted by the
  gate): written by `make optimise` from v3 under banking's s14 guide, Sonnet at high effort with
  `parallel_calls: true`; test 6 → 14 (p = 0.004), train 12 → 29 (`20261004T222002Z`, test
  `20261004T113341Z`). v3 before that (4 Oct, the person's call): v1's prompt with AllTools
  (`alltools_minilm`), native calls and the identity note. Loop cycles start from v30; CI's gate
  needs the sandbox and MiniLM to re-score it (`.github/workflows/ci.yml`).
- **Telecom's champion is v3** (26 Oct 2026, the person's call, a `model swap`, s36–s37): v2's
  prompt unchanged on `deepseek-flash` (thinking high) through Pydantic AI (`backend: pydantic_ai`,
  native tools, one call a reply), so the champion and every fork of it call DeepSeek's API under the
  billing exception above. Like for like with v2 (split v3, seed 300, the Haiku 5.5 customer at high,
  `tau2_loop/2`): train 61/74 (`20261025T120059Z`, the smoke `20261025T104429Z` extended), test 31/40
  (`20261025T120225Z`) against v2's 45 and 24. The gate's one-sided McNemar clears each split alone
  (train fixed 21, broke 5, p = 0.001; test fixed 9, broke 2, p = 0.033; two-sided over both p = 0.0002);
  Hard persona 20 of 36. The model and the tool mode changed together. Step one cost $0.93 on
  DeepSeek. Results and the 22 failures: `.lavish/s37_v3-deepseek-results.html`. Only the agent's
  turns train a student in tau-telecom-sft (its mask), so the Claude customer is fine there (the person's call).
  v2 before it (16 Oct 2026, the person's call, a `model swap`, s27): v1 on
  `claude-haiku-5-5` at high effort, its prompt unchanged, played against a Haiku 5.5 customer at high
  (`runner.DOMAIN_CUSTOMER`, telecom's default from s27) on telecom split v3: all 114 drawn afresh, seed
  300, 74 train / 40 test by symptom × persona (`config.STRATA`; v1's sides not kept, the v1 and v2 lists
  stay in the file). Train 45/74 (`20261016T124631Z`, a 6-task smoke extended), test 24/40
  (`20261016T112041Z`); Hard persona 6 of 36 across both. Promoted without re-playing v1, whose 19/20
  and 19/20 were on v1's 20/20 cut with a Haiku 4.5 customer before `tau2_loop/2`: not comparable.
  Results and the failures: `.lavish/s28_telecom-v2-results.html`.
- **Banking's base is v1, its split is v3** (3 Oct 2026): v0 is retired and
  deleted; every banking experiment is scored on split v3's 60 train / 37 test
  tasks. v1's runs were extended to it (`make extend RUN=`: only the new tasks
  played, joined to the old run): train `20261002T235638Z`, test
  `20261003T003126Z`. Never re-create banking v0 or score banking on another
  task set. A plain `make eval` runs v1, the oldest version left, never a later
  champion (`versions.base_version`).
- **Retrieval, tool mode and the identity note are version settings** (s13, 4 Oct 2026),
  frozen in `agent.yaml` like the model: `retrieval:` (banking's variant; absent = today's
  `bm25_grep`), `tool_mode: json|native` (native: the model calls the tools and each call
  returns to tau2 unrun, `llm/core.py`), `identity_note: true` (`compose.IDENTITY_NOTE`, the
  CLI's account email is not the customer's), `parallel_calls: true` (s14, native only: every
  tool call of a reply kept; before it the core kept the first, so v1–v3 made one call a turn).
  `customer_tools: true` (s22, 11 Oct 2026, v22, the person's call): the prompt ends with the tools
  the customer holds from the start (`compose.customer_tools_note`, read from tau2's customer
  toolkit, the discoverable ones left out); before it the agent knew only the ones it hands over.
  Change them with `make fork … RETRIEVAL= TOOL_MODE= IDENTITY_NOTE=true PARALLEL_CALLS=true
  CUSTOMER_TOOLS=true`, or on `make optimise`, never a loop edit. The local AllTools variants
  (`eval/retrieval.py`: `alltools_minilm`, `alltools_qwen3_0_6b`) need sandbox-runtime,
  ripgrep and sentence-transformers wherever their runs are played or re-scored.
- **`make optimise` writes a version and scores nothing** (s14, 4 Oct 2026): one optimiser
  session on the source's train failures (default the champion). `EFFORT=`, `MODEL=`,
  `PARALLEL_CALLS=true` set the new version's `agent.yaml`, written and frozen by the harness
  before the session, never by the optimiser. Play it with `make eval`, gate it with `make
  challenge` (its ledger entry carries the diagnosis, kind `optimised`). Every optimiser reads
  the policy its source's run had, banking's documents in `.context/kb/`, and never `.lavish/`
  (fenced: the pages quote test results). `checks.py` may also define `check_reply(text,
  state)`, which sends a text reply back once, as `check_write` does a write.
- **The optimiser may edit the version's surfaces only**: `system.md` and
  `helper.py` (`MODE=classic`), plus `checks.py`, `memory.py`, `guidance.py`
  when a routing diagnosis names them (`MODE=routing`, s09). It never reads
  `runs/`, `data/`, `loop/` or `vendor/`. "Improve the agent" means
  `make loop DOMAIN=…`, not a hand edit — a hand edit without a re-run fails
  the CI gate.
- **Run folders are immutable** once scored. Fix the code and re-run.
- **The test split is never shown to an optimiser.** It runs once per challenger,
  promoted or held, and the gate never reads it, except banking's
  (`config.GATE_ON_TEST`, the person's call, 3 Oct 2026): there the optimiser
  reads all 60 train tasks and promotion compares the challenger's test run with
  the champion's. No test conversation or test task id reaches a prompt
  (`optimiser._redact`), only the gate's pass counts.
- **The LLM judge learns from optimised answering agents only** (s11): never
  v0's traces. J0's labels skip them (`labels.UNOPTIMISED`), so the golden
  answers, replays and the judge loop never see them. Never add a v0 run to
  the judge's data, and never re-deal its folds. The data is closed at the runs
  its committed labels hold (the person's call, 3 Oct 2026,
  `labels.CLOSED_AT`): a run scored later, of any agent or domain, never joins
  the labels, golden answers, replays, the judge loop, the pending queue or Evals.
- **The LLM judge is called only at a write or a transfer, before it runs**
  (s11): never on a text reply. J0 marks those checkpoints `judged`
  (`labels.JUDGED_KINDS`); Evals, the review queue and the judge's bar show
  only them. The plan judge (j1–j3, text replies) is retired. No judge is
  replayed until the person has confirmed the golden answers.
- **A passed conversation is confirmed by the grader** (s11, the passed rule):
  tau2 matched its database to gold's, so every write and transfer in it is
  golden `allow` (`review.effective_verdicts`), whatever the annotator said; no
  person checks it and `make judge-gold` calls no model for it. A person ticks
  each failed one in Evals: the first call the judge must block, or none.
- **workflow_rag researches train only** (s16, 6–7 Oct 2026): banking's second agent,
  `rag_agents/<domain>/rN/`, is frozen like an answering version (a change is the next rN), and
  its sessions under `rag_agent_runs/` are immutable. The library v6 and v7 look up
  (`find_workflow`) holds only train-question sessions; a mid-conversation `request_workflow`
  reads only the agent's words and is never cached. Test is held out of optimisation, not hidden
  (the person's call): Evals shows each test question's workflows as `golden.RULES` map them,
  and `test_counts.json` stays counts only. v7 (v6 at Sonnet medium) was a held experiment:
  train 37/60 and test 12/37 against v4's 29 and 14 (`.lavish/s17_…`).
  r2 (s20, 7 Oct 2026, the person's calls) merges instead of replacing: seeded with r1's 64
  workflows, `make rag-build` runs the train questions one at a time in id order, each researched
  then merged into the jobs it shares (`merge.md`); `workflows/rubric.py` checks every merge
  without a model (nothing lost that the changelog does not name, no quote not found), a failure
  is sent back once, and a merge that still fails keeps the previous version. The rubric is in
  r2's prompt; no reviewer yet (saved for optimising), and no gold or v7 outcome reaches r2.
  v8 = v7 with `workflows: r2` only (`make fork FROM=v7 WORKFLOWS=r2`). r2's build was paused at
  34 of 60 (the person's call, 7 Oct 2026) for r3 (s21): r2's library as its seed (pinned in
  `rag_library/…/seed.json`), the other 26 questions only (`queue: after_seed`), shuffled, 4
  workers. Research takes no lock; a decide turn names the jobs a merge writes, `workflows/store.py`
  locks them all at once (a lease with a fencing token), the merge reads their newest versions,
  and a commit is refused unless every version it read is still the head. r3's library is its
  commit log, not session order; `make rag-locks` and the Agent tab show who holds what. Every
  message the harness sends is saved as a `user` event, so a session replays turn for turn. r4 (8 Oct
  2026, the person's call, not run) is r3 at less cost, since r3 cost 1.6× r2 a question: a turn
  that must write keeps the tools listed and refuses a call (`keep_tools`; dropping them changed the
  prompt's first block, so r3's decide turns read 3% from cache), and a merge into one library job
  may be written as edits on its newest version (`merge_write: edits`, `workflows/edits.py`), which
  the harness applies before the same rubric. Seeded with r3, it queues nothing r3's library merged.
  **r3 also researches test** (8 Oct 2026, the person's call, `make rag-build RAG=r3 SPLIT=test`;
  the default stays train only, and the viewer still refuses a test question): each test question
  gets the same step before answering that each train question had, a workflow researched from its
  customer's script, never from gold, and v8 reads the library on test exactly as on train (one
  `find_workflow` over the whole library, no split or task filter). Test stays held out of
  optimisation: no test outcome reaches a prompt. The script is more than the customer's opening
  words (their details and how they will react), so a version without this step, v4 or v7, is a
  different pipeline, not the same agent with less data. v8's train run is its smoke (14/20, run
  `20261007T224313Z`, on r3 before test went in) extended by the other 40 (`make extend NOTE=`).
- **workflow_rag is optimised one defect at a time** (s22, 9 Oct 2026, the person's call,
  `.lavish/s22_v8-failure-diagnosis.html`): each change is a new rN seeded with the last, one
  train question that triggers the defect is researched and merged, and the defect's failed
  conversations are scored by a fork of v8 reading it (`make fork … WORKFLOWS=rN WHY=`); the
  person reviews before the next defect. A change is a general reading rule or a code check,
  never a rule naming a case or a gold answer. r5 (rule 1 + rubric D10), r6 (rules 2–3 + D9),
  r7 (a merge re-reads every old step: kept, rewritten or removed; D12), r8 (rules 4–5), r9
  (rules 6–7, D3), r10 (rule 8, D4), r11 (rule 9,
  D5), r12 (rules 10–11, D6: 0 of 4). **From r13 workflow_rag reads the tools' own
  descriptions** (`tool_docs: true`, the person's call, 10 Oct 2026): a `tool_description` research
  tool returns tau2's description of any tool, the text the answering agent reads when it unlocks
  it, and the decide and merge turns show the description of every tool the jobs call
  (`toolspec.describe`). Every later rN keeps it. r13 put D6 at 3 of 4. D7 (all test): r14 (rule
  12) 1 of 3, since no train question merges into the referral-link workflow; r15 (rule 10's pointer
  sentence) 0 of 3; r16 (rubric D13: a tool description's knowledge-base pointer is followed) fixed
  the transfer ban, 1 of 3; r17 (rule 13, and `describe_named`: the decide and merge turns describe
  every tool a job names) put the customer's own `submit_referral` back, still 1 of 3, because the
  agent hands over a tool the customer already holds; v22 (v21 + `customer_tools`) 2 of 3, not yet
  scored on the 29 conversations whose gold has the customer run their own tool. v23 (v22 on
  `claude-sonnet-5-5`, played with a Haiku 5.5 customer, the person's call) is held: train 43 of 60
  and test 20 of 37 against v8's 38 and 21 (test fixed 5, broke 6, p = 0.726; train `20261011T055438Z`,
  test `20261011T055440Z`), not like for like since v8's customer was Sonnet 5. From s25 (15 Oct
  2026, the person's call) banking experiments play the Haiku 5.5 customer at high effort, one trial
  on v23's 34 failures, and a change ships as an rN plus a vN together: v26 (v24 + r18) is the
  baseline at train 6/17 and test 5/17. r19 re-merged r18's research with the draft as the base
  (`make rag-remerge`, `drafts_from`, `merge_base: draft`, `review_binding`); v27 (v26 reading it,
  plus the steps view) is held at 7/17 and 3/17. The draft-first merge dropped rules that were
  backed by a quote, so it is not the merge from r20 on (`r19/changes.json`). **Every rN from r5
  has `changes.json`** (`based_on`, `seed`, why, each file's change); a test fails when it does not
  match the files that differ from its base.
- **Visuals follow DESIGN.md**: tokens verbatim, assertion headings, one `<em>`
  per page, every number with its denominator. Never the Tailwind/DaisyUI fallback.
- Never add `.lavish/` to `.gitignore`.
