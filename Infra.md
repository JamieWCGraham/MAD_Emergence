I'd build **Project C as a local scientific experimentation platform for multi-agent language model dynamics**, with a Python research engine and a lightweight interactive frontend.

The frontend should function as a research instrument: something that makes it easy to configure experiments, observe emergent behaviour and inspect individual agent trajectories without constantly modifying code.

## **Proposed interface**


Here's a revised interactive concept for the **Project C Research Workbench**. You can change the population size, model composition, interaction topology and debate parameters.

# **PROJECT C**

Collective Intelligence Research Workbench

Local preview

ExperimentTrajectoriesAnalysis

### **Experiment configuration**

Inference backend

Ollama · Local

Update dynamics

Synchronous

Population size

4816

Model families

124

Interaction topology

Ring

Complete

Star

Modular

**Interaction network**

8 nodes · 8 edges

Qwen3

Gemma 3

Llama 3.1

Mistral

Mean degree

## **2.00**

Graph density

## **29%**

Family entropy

## **1.39**

Debate rounds

**3**

Temperature

**0.7**

BenchmarkGSM8K · 10 questions

Estimated inference calls

# **320**



The three tabs are interactive. The experiment builder calculates real graph properties and inference-call estimates from your selected configuration. The trajectory and analysis tabs use illustrative data.

For the actual Cursor implementation, I'd retain this visual direction: minimal, scientific, interactive and focused on the experimental variables. The network visualization should be central to the interface, given the importance of interaction topology to your research.


This is an interactive interface concept, not a connected inference application.

## **Cursor master scaffolding prompt**

Paste the following into Cursor in an empty `project-c` repository.

# Project C: Nonlinear Dynamics of Collective Intelligence in Language Models

## 1. Project objective

Build a reproducible scientific research platform for investigating emergent collective reasoning dynamics in populations of interacting large language models.

The central research question is:

Under what conditions do interactions between language models improve collective reasoning, and under what conditions do they amplify errors and produce biased consensus?

The platform should support research at the intersection of statistical physics, nonlinear dynamics, network science, multi-agent debate and mechanistic interpretability.

The initial research direction is to investigate whether heterogeneous model populations and constrained interaction topologies can increase error correction while reducing erroneous consensus.

Prioritize scientific validity, modularity, reproducibility, experimental control and ease of use.

## 2. Technology stack

### Backend

- Python 3.12
- uv for dependency management
- FastAPI
- Pydantic
- OpenAI Python SDK for compatible inference endpoints
- NetworkX
- NumPy and SciPy
- Pandas and PyArrow
- Hugging Face Datasets
- SQLite for experiment metadata
- Parquet and JSONL for experimental observations
- Pytest
- Ruff

### Frontend

- Next.js with App Router
- TypeScript
- Tailwind CSS
- shadcn/ui
- React Flow for interaction network visualization
- Recharts for scientific plots
- TanStack Query for API state management

### Inference

Initially use Ollama for free local inference on Apple Silicon.

Support vLLM through an OpenAI-compatible API for future cloud GPU experiments.

Design an additional Hugging Face Transformers backend interface for future access to hidden states, logits, attention patterns and activation interventions.

Do not implement mechanistic interpretability functionality in the initial milestone.

## 3. Repository structure

```
project-c/
├── README.md
├── Makefile
├── .env.example
├── .gitignore
├── backend/
│   ├── pyproject.toml
│   ├── src/
│   │   └── project_c/
│   │       ├── api/
│   │       ├── inference/
│   │       │   ├── base.py
│   │       │   ├── ollama.py
│   │       │   ├── vllm.py
│   │       │   └── mock.py
│   │       ├── agents/
│   │       ├── topology/
│   │       ├── dynamics/
│   │       ├── benchmarks/
│   │       ├── evaluation/
│   │       ├── metrics/
│   │       ├── experiments/
│   │       ├── storage/
│   │       └── schemas/
│   └── tests/
├── frontend/
├── configs/
│   ├── models.yaml
│   └── experiments/
├── notebooks/
├── scripts/
├── docs/
└── results/
```

Keep the research engine independent of FastAPI and the frontend. Every experiment must also be executable through a Python CLI.

## 4. Inference abstraction

Create a common inference provider interface.

Each inference request must support:

- Model identifier
- Messages
- Temperature
- Top-p
- Maximum generation tokens
- Random seed where supported
- Optional token log probabilities

Each inference response must include:

- Raw generated text
- Model identifier
- Provider identifier
- Input token count where available
- Output token count where available
- Generation latency
- Stop reason
- Raw provider metadata
- Optional token log probabilities

Implement asynchronous generation and configurable concurrency limits.

Provide a deterministic mock backend for testing without downloading models.

Do not silently substitute models or inference parameters.

Record unsupported provider capabilities explicitly.

## 5. Initial local models

Support the following Ollama models:

- qwen3:4b
- gemma3:4b

Allow additional model families to be registered through configuration without modifying the experiment engine.

Support future models from the Qwen, Llama, Gemma and Mistral families.

Do not require all models to remain loaded simultaneously.

Provide an inference health check that detects installed models, endpoint availability and basic generation capability.

## 6. Agent population

An agent is an independent instance of a language model with its own state and interaction history.

Each agent must have:

- Unique agent ID
- Model family
- Model checkpoint identifier
- Inference configuration
- Current answer
- Current reasoning
- Historical answers
- Historical reasoning
- Optional confidence information
- Interaction history

Multiple agents may share the same underlying model weights.

Support homogeneous and heterogeneous populations.

Allow arbitrary model compositions, including balanced and asymmetric populations.

Support population sizes of 2–32 agents initially, without imposing architectural limits on future population sizes.

## 7. Network topology

Represent interactions using a graph adjacency matrix.

Implement:

- Fully connected networks
- Ring networks
- Star networks
- Erdős–Rényi random networks
- Watts–Strogatz small-world networks
- Modular stochastic block networks
- Custom adjacency matrices

Support directed and undirected graphs.

Define the adjacency convention explicitly: A[i,j] indicates that agent i receives information from agent j.

Record graph generation seeds and the complete adjacency matrix for every experiment.

Provide graph diagnostics:

- Number of nodes
- Number of edges
- Mean degree
- Degree distribution
- Clustering coefficient
- Connected components
- Adjacency eigenvalues
- Spectral radius
- Laplacian eigenvalues
- Algebraic connectivity where mathematically applicable

Distinguish structural graph properties from empirically measured influence.

## 8. Debate dynamics

Implement synchronous discrete-time updates.

At initialization, each agent independently answers the same question without observing other agents.

At every subsequent round:

1. Freeze all agent states from the previous round.
2. Construct each agent's prompt from its own previous answer and the previous-round responses of its graph neighbours.
3. Generate revised responses independently.
4. Parse and evaluate all revised responses.
5. Commit the new population state simultaneously.
6. Persist the complete round trajectory.

Never allow agents to observe another agent's current-round response during synchronous updates.

Support configurable peer presentation order, reasoning visibility and conversation history policy.

The default history policy should expose only the previous-round state, avoiding uncontrolled context growth.

Provide an option to randomize peer presentation order reproducibly.

Keep prompt templates versioned.

## 9. Experimental conditions

Implement the following baseline conditions:

### Independent sampling

Agents independently answer the question without communication.

Aggregate their answers using majority voting.

### Budget-matched independent sampling

Generate independent answers using the same number of inference calls as the debate condition.

Match model-family composition where possible.

### Private self-revision

Agents revise their own previous answers without observing peers.

### Fully connected debate

Agents observe all other agents' previous-round responses.

### Topologically constrained debate

Agents observe only their graph neighbours.

Support comparisons using both generation-call budgets and actual token consumption.

Do not claim compute equivalence solely from equal inference-call counts.

## 10. Benchmark integration

Initially support:

- Custom manually entered questions
- GSM8K
- A small bundled synthetic reasoning dataset

Design a benchmark adapter interface for future integration of:

- MATH
- MMLU
- GPQA
- Published multi-agent debate benchmarks

Each benchmark item must contain:

- Question ID
- Question text
- Ground-truth answer
- Dataset identifier
- Dataset revision
- Split
- Optional difficulty metadata

Keep ground-truth answers inaccessible to inference prompts.

Implement deterministic answer extraction and normalization for numerical answers.

Store raw responses and parsed answers separately.

Explicitly track parsing failures rather than silently treating them as ordinary wrong answers.

Report parser coverage alongside accuracy.

## 11. Scientific observables

Implement the following metrics.

### Individual accuracy

Fraction of valid agent responses that are correct at each round.

Report the treatment of invalid responses separately.

### Collective accuracy

Fraction of benchmark questions for which the aggregated population answer is correct.

Define a deterministic, documented tie-breaking policy.

### Correction probability

Probability that an incorrect agent becomes correct in the subsequent round.

### Corruption probability

Probability that a correct agent becomes incorrect in the subsequent round.

Record transition denominators and exclude or separately categorize invalid transitions.

### Answer entropy

Shannon entropy of the empirical answer distribution across agents.

### Consensus

Fraction of agents selecting the modal answer.

### Erroneous consensus

Unanimous agreement on an incorrect answer.

Also support configurable near-consensus thresholds.

### Pairwise error correlation

Correlation between agent correctness indicators across benchmark questions.

Compute separately by round.

Return undefined values when variance is zero.

### Population heterogeneity

Shannon entropy of the model-family composition.

### Model influence

Initially measure observational answer-adoption frequencies.

Do not interpret observational adoption as causal influence.

Design future support for randomized message interventions.

## 12. Experiment storage

Each experiment must have a unique run ID and an immutable configuration snapshot.

Persist:

- Experiment configuration
- Git commit hash where available
- Model identifiers and checkpoint revisions where available
- Inference provider and version
- Prompt template version
- Benchmark revision
- Random seeds
- Graph adjacency matrix
- Agent population composition
- Raw inference requests and responses
- Parsed answers
- Evaluation results
- Token usage
- Timing information
- Per-round metrics
- Run status and errors

Use SQLite for run indexing and metadata.

Use JSONL or Parquet for detailed trajectory data.

Support resumable runs with completed question-round checkpoints.

Never overwrite previous experimental results.

## 13. Backend API

Implement the following endpoints:

```
GET    /health
GET    /models
GET    /benchmarks
GET    /topologies
POST   /experiments/validate
POST   /experiments
GET    /experiments
GET    /experiments/{id}
GET    /experiments/{id}/metrics
GET    /experiments/{id}/trajectories
GET    /experiments/{id}/events
POST   /experiments/{id}/cancel
POST   /experiments/{id}/resume
GET    /experiments/{id}/export
```

Use server-sent events for live experiment progress.

Run experiments in a background worker so HTTP requests remain responsive.

Persist run state and handle interruption gracefully.

Bind services to localhost by default.

## 14. Frontend design

Create a minimal, polished scientific research workbench.

The design should feel like a modern computational research environment rather than a commercial AI chatbot.

Use a neutral colour palette, restrained typography, generous whitespace and compact scientific visualizations.

Support light and dark modes.

### Page 1: Experiment Builder

Provide controls for:

- Experiment name
- Inference provider
- Model population composition
- Number of agents
- Network topology
- Graph parameters
- Number of debate rounds
- Temperature
- Maximum generation tokens
- Benchmark
- Sample size
- Random seed
- Experimental condition

Display an interactive network graph that updates when topology or population composition changes.

Colour nodes by model family.

Allow clicking a node to inspect its configuration.

Display an estimated number of inference calls before launching the experiment.

Support custom questions and benchmark batches.

Allow users to save and load experiment configurations.

Provide a prominent Run Experiment button.

### Page 2: Live Experiment

Display:

- Experiment progress
- Current question
- Current round
- Active model
- Completed inference calls
- Elapsed time
- Token consumption
- Errors and warnings

Show the interaction network with node colours indicating correctness when ground truth is available.

Provide a round selector and agent inspector.

Display individual agent responses, reasoning and answer transitions.

Support cancellation.

### Page 3: Trajectory Explorer

Provide a question selector and round slider.

Visualize how individual agents change their answers across rounds.

Display an answer-transition matrix or heatmap.

Allow inspection of:

- Initial response
- Peer responses received
- Revised response
- Correctness transition
- Exact inference prompt

Highlight correction, corruption and unchanged states.

### Page 4: Analysis

Provide scientific plots for:

- Individual accuracy versus round
- Collective accuracy versus round
- Answer entropy versus round
- Consensus versus round
- Correction and corruption probabilities
- Erroneous consensus frequency
- Pairwise error-correlation heatmaps
- Model-family performance
- Token consumption versus accuracy

Allow multiple experiment runs to be compared on the same plots.

Display sample sizes and metric definitions.

Include question-level bootstrap confidence intervals for benchmark accuracy comparisons where appropriate.

Do not fabricate confidence intervals for insufficient data.

Support CSV and Parquet export.

### Page 5: Experiment History

Display a searchable table of previous runs.

Include:

- Experiment name
- Date
- Population size
- Model composition
- Topology
- Benchmark
- Number of rounds
- Final collective accuracy
- Token consumption
- Run status

Allow reopening, duplicating, resuming and exporting runs.

## 15. Example experiment configuration

```
name: local_ring_baseline
seed: 42

inference:
  provider: ollama
  base_url: http://localhost:11434/v1
  max_concurrency: 1

population:
  models:
    - id: qwen3:4b
      count: 2
    - id: gemma3:4b
      count: 2

topology:
  type: ring
  directed: false

dynamics:
  condition: debate
  update: synchronous
  rounds: 2
  temperature: 0.7
  max_tokens: 1024
  history_policy: previous_round
  peer_order: randomized

benchmark:
  name: gsm8k
  split: test
  sample_size: 10

aggregation:
  method: majority_vote
  tie_break: seeded_random
```

## 16. Testing requirements

Implement unit and integration tests for:

- Graph generation
- Adjacency matrix conventions
- Synchronous update correctness
- Model population construction
- Prompt construction
- Answer extraction
- Majority voting
- Correction and corruption metrics
- Entropy calculations
- Error correlation
- Deterministic mock inference
- Experiment serialization
- Run resumption
- API validation

Include a test proving that no current-round response leaks into another agent's synchronous update.

Include a test proving that benchmark answers are not exposed to inference prompts.

Include synthetic trajectories with analytically known metric values.

## 17. Developer experience

Provide commands equivalent to:

```
make setup
make doctor
make dev
make test
make smoke-test
```

`make setup` installs backend and frontend dependencies.

`make doctor` checks Python, Node, Ollama, available models and endpoint connectivity.

`make dev` starts the backend and frontend.

`make smoke-test` runs a deterministic mock experiment.

Provide a README with exact local installation instructions for macOS.

Provide a separate RunPod and vLLM migration guide.

The frontend must be usable without cloud accounts or paid APIs.

## 18. Implementation milestones

### Milestone 1: Local vertical slice

- Initialize repository.
- Implement mock and Ollama inference providers.
- Implement four-agent synchronous debate.
- Implement ring and fully connected topologies.
- Support manually entered questions.
- Implement experiment configuration UI.
- Display live responses and answer trajectories.
- Persist completed experiments.
- Add essential tests.

### Milestone 2: Benchmark experimentation

- Integrate GSM8K.
- Implement independent sampling and private revision.
- Implement budget-matched baselines.
- Add scientific metrics.
- Add experiment history and comparison plots.
- Support export and reproducible configurations.

### Milestone 3: Expanded collective dynamics

- Add remaining graph topologies.
- Add larger heterogeneous populations.
- Add spectral graph diagnostics.
- Add parameter sweeps.
- Add uncertainty estimates.
- Improve batching and checkpoint resumption.

### Milestone 4: Cloud inference

- Implement vLLM provider.
- Document RunPod deployment.
- Support model-family batching.
- Support four or more model families.
- Benchmark inference throughput and cost.

### Milestone 5: Future scientific extensions

- Hidden-state extraction
- Logit-based belief representations
- Activation interventions
- Empirical influence matrices
- Adaptive interaction networks
- Spectral stability analysis
- Detection of partially synchronized populations

Do not implement Milestone 5 until the behavioural experimental framework is validated.

## 19. Acceptance criteria for the first working version

The user must be able to:

1. Start the application locally.
2. Select two installed Ollama model families.
3. Create a four-agent population.
4. Select a ring or fully connected topology.
5. Enter a reasoning problem.
6. Run two synchronous debate rounds.
7. Observe all agent responses and answer transitions.
8. Inspect the exact information each agent received.
9. Save and reopen the experiment.
10. Export its complete trajectory.
11. Run the same experiment from the CLI.
12. Execute automated tests without requiring live model inference.

## 20. Implementation instructions

Begin by creating a concise architecture document and implementation plan.

Then implement Milestone 1 completely as a working vertical slice.

Do not generate placeholder pages for every future feature.

Do not introduce unnecessary infrastructure, authentication, hosted databases or external services.

Do not use LangChain or LangGraph.

Use plain Python for the experimental engine.

Keep scientific computations independently testable.

Document all methodological assumptions.

Prefer simple, correct implementations over premature optimization.

After implementation, run the tests and smoke experiment, fix failures and provide exact commands for launching the application.

The final product should be an extensible scientific instrument for original research into collective intelligence and interacting language model systems.

## **Getting started on your Mac**

Before running Cursor, install the local prerequisites:

```
brew install uv node ollama
```

Start Ollama:

```
ollama serve
```

In a separate terminal:

```
ollama pull qwen3:4b
ollama pull gemma3:4b
```

Create the repository:

```
mkdir project-c
cd project-c
git init
cursor .
```

Then paste the specification into Cursor.

## **What your first successful experiment should look like**

Illustrative trajectory — synthetic data

Initial accuracy

# **50%**

Final accuracy

# **100%**

Final consensus

# **100%\***

\*Assuming all correct answers normalize to the same answer. Actual consensus must be calculated from answer identities, not correctness alone.

Eventually, I'd want you to be able to select a network topology, vary population heterogeneity, run a benchmark and immediately visualize the resulting collective dynamics.

**That is the foundation of a computational laboratory for Project C.**

I've deliberately chosen Next.js and FastAPI because they fit your existing engineering experience, while keeping the scientific engine independently executable in Python. The specification is ambitious, but Cursor should initially implement only Milestone 1. I haven't tested this scaffold against your Mac's hardware or executed the proposed codebase.

Don't spend more than a few days polishing the interface before starting actual experiments. The frontend should accelerate your science, not become another software product competing for your time.

- Additional checks

Retain SQLite for experiment metadata, run status and checkpoint management.

Use append-only JSONL for raw inference records and Parquet for structured experimental datasets.

Add DuckDB as the analytical query layer for querying Parquet datasets directly.

Replace Recharts with Plotly.js for scientific visualizations, including heatmaps, trajectory plots, confidence intervals and parameter sweeps.

Store each experiment in a self-contained directory with its configuration, reproducibility manifest, adjacency matrix, raw responses, trajectories and computed metrics.

Ensure experimental datasets are portable between local development and RunPod environments.

Keep the application entirely local-first. Do not introduce Supabase, authentication, hosted databases or unnecessary cloud dependencies.

Update the architecture documentation and implementation plan accordingly.