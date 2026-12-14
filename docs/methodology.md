# Methodological assumptions

* **Adjacency**: `A[i,j] = 1` ⇔ agent *i* receives agent *j*'s previous-round response. Agents never see themselves as peers (no self-loops) but always see their own previous response. Agent order = order models are listed in the config (`a0…`), which fixes how model families are placed on the graph. Structural graph diagnostics are *not* empirical influence.
* **Synchronous updates**: round *t* prompts depend only on round *t−1* committed state. History policy `previous_round` exposes nothing older.
* **Peers are anonymous** in prompts ("Peer 1", …). Peer order is ascending agent id or a seeded shuffle per (question, round, agent). Reasoning visibility is `full` or `answer_only`.
* **Seeds**: everything random is derived from the single master seed via SHA-256 of labelled tuples (peer order, request seeds, tie-breaks, benchmark sampling). Providers that support `seed` receive a per-request seed; unsupported seeds are recorded, not hidden. Ollama/vLLM sampling is still subject to hardware non-determinism; the mock is bit-exact.
* **Answer extraction**: last `ANSWER: <x>` line (else last `\boxed{}`) after stripping `<think>` blocks. No "last number in text" fallback: a missing final answer is a **parse failure**, reported separately from wrong answers. Numeric answers are canonicalised (commas, `$`, `%`, fractions, trailing zeros); other answers are case/whitespace-normalised strings. Generation errors are recorded as `error` and count as invalid.
* **Invalid responses** never vote and are excluded from entropy/consensus/accuracy denominators, but are counted (`n_invalid`, parser coverage). Invalid transitions are excluded from correction/corruption denominators and counted separately.
* **Individual accuracy**: correct valid responses / valid responses, pooled over agents and questions with ground truth.
* **Collective accuracy**: plurality vote over valid answers per question. Questions with no valid answer count as incorrect and are reported (`n_no_valid_vote`). Ties: `seeded_random` (uniform over the sorted tied answers using an RNG derived from (seed, question, round)), `lexicographic`, or `first` (agent order). Ties broken are counted.
* **Answer entropy**: Shannon entropy (bits) of the answer distribution over valid agents, averaged over questions. **Consensus**: share of valid agents on the modal answer. Both are computed from answer *identities*, not correctness.
* **Erroneous consensus**: all agents valid, identical and incorrect (configurable near-consensus threshold in the metric function; invalid responses count in the denominator).
* **Correction / corruption**: `P(correct at t | incorrect at t−1)` and `P(incorrect at t | correct at t−1)` over agent–question pairs valid at both rounds; denominators are always returned.
* **Population heterogeneity**: Shannon entropy (bits) of the model-family composition.
* **Questions without ground truth** are allowed; accuracy-type metrics are then undefined (not zero).
* **Compute accounting**: both generation calls and provider-reported tokens are stored per call; equal call counts are not treated as equal compute.
* **Uncertainty**: no confidence intervals are reported in Milestone 1 (insufficient design for question-level bootstrap); they arrive with the benchmark milestone.
* **Qwen3 thinking**: Qwen3 emits long reasoning traces that consume `max_tokens`. A truncated response has no final answer and is logged as a parse failure; use `max_tokens ≥ 2048`.
