# Agents (Phases 5-7)

The workflow lives in `graph.py`:

- `build_graph()` compiles the LangGraph flow: planner -> retriever -> interviewer -> wait_answer -> evaluator -> planner.
- `start_round()` and `submit_answer()` provide a simple human-in-the-loop API for the CLI runner.
- `app/evaluation/evaluator.py` provides the Phase 6 rubric evaluator with strict JSON parsing and retry.
- `planner.py` provides the Phase 7 adaptive rules for difficulty and weak-topic routing.
- `--mock-llm` keeps the CLI smoke test offline by using deterministic questions and heuristic scoring.

Run a local 3-round smoke test with:

```bash
python scripts/run_interview.py --auto-answer
```

See [docs/agents.md](../../docs/agents.md) and [docs/state_schema.md](../../docs/state_schema.md).
