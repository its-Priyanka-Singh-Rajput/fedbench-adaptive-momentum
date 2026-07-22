# Architecture

FedBench simulates a federated learning system entirely in-process on a
single CPU machine: one "server" process orchestrates rounds, and N
"clients" are simulated as in-memory data subsets that each run local SGD.
No actual network communication happens (this is a research/benchmark
harness, not a production FL deployment) -- see the "At production scale"
section in the README for what a real deployment would add.

## Component overview

```mermaid
flowchart TD
    subgraph Data
        A[CIFAR-10 raw data<br/>data/fetch_data.py] --> B[Train subset<br/>~8,000 images]
        B --> C[Dirichlet non-IID partition<br/>src/partition.py]
        C --> D1[Client 0 data]
        C --> D2[Client 1 data]
        C --> D3[...]
        C --> D4[Client N data]
    end

    subgraph Benchmark["src/benchmark.py"]
        E[For each aggregator strategy] --> F[fl_server.run_federated_training]
    end

    subgraph Round["One communication round (src/fl_server.py)"]
        F --> G1[Client 0: local_train]
        F --> G2[Client 1: local_train]
        F --> G3[...]
        F --> G4[Client N: local_train]
        G1 & G2 & G3 & G4 --> H{Aggregator<br/>src/aggregators.py}
        H -->|FedAvg| H1[Weighted average]
        H -->|FedProx| H2[Weighted average<br/>+ client-side prox term]
        H -->|SCAFFOLD| H3[Weighted average<br/>+ control-variate update]
        H -->|AEMA| H4[Heterogeneity-adaptive<br/>EMA of global model]
        H1 & H2 & H3 & H4 --> I[New global model]
        I --> J[Evaluate on held-out test set]
        J --> K[Log round metrics]
    end

    K -->|next round| G1
    K --> L[results/benchmark_results.json]
    L --> M[app/streamlit_app.py<br/>results explorer]
    D1 & D2 & D3 & D4 --> G1
```

## Module responsibilities

| Module | Responsibility |
|---|---|
| `data/fetch_data.py` | Download/load CIFAR-10 (or synthetic fallback), subset to a benchmark-sized training set. |
| `src/partition.py` | Dirichlet-distribution label-skew partitioning of the training subset across N simulated clients; a non-IID-ness scoring helper. |
| `src/model.py` | `SmallCNN`: a small 2-conv-block CNN classifier shared as the architecture for every aggregator. |
| `src/fl_client.py` | `local_train`: one client's local SGD pass, with optional FedProx proximal term or SCAFFOLD control-variate correction. |
| `src/aggregators.py` | Server-side aggregation math for FedAvg, FedProx, SCAFFOLD, and AEMA. This is where the AEMA formula lives. |
| `src/fl_server.py` | Orchestrates a full run of `num_rounds` communication rounds for one strategy: calls `local_train` per client, dispatches to the right aggregator, evaluates the global model each round. |
| `src/benchmark.py` | Runs all four strategies under an identical client partition/seed/schedule, writes `results/*.json`. |
| `app/streamlit_app.py` | Reads a results JSON file, renders convergence curves, final-round comparison table, client label-distribution histogram, and AEMA's per-round heterogeneity/momentum trace. |
| `tests/` | Unit tests for aggregator math, partition non-IID-ness, and an end-to-end tiny-config benchmark smoke test. |

## Data flow per round

1. Server sends the current global model weights to all N clients (in this
   in-process simulation: just passes the `state_dict`).
2. Each client runs `local_epochs` epochs of local SGD on its own Dirichlet-
   partitioned data subset, starting from the global weights.
   - FedProx clients add a proximal penalty term to their local loss.
   - SCAFFOLD clients correct each local gradient step using the
     difference between the server's and their own control variate, and
     return an updated control-variate delta alongside their new weights.
3. Server aggregates the returned client weights:
   - FedAvg / FedProx: sample-count-weighted average.
   - SCAFFOLD: sample-count-weighted average of weights + averaged update
     of the global control variate.
   - AEMA: compute the fresh weighted average, measure this round's
     client-update heterogeneity, map it to an adaptive EMA momentum
     coefficient, and blend the fresh average into the running EMA of the
     global model.
4. Server evaluates the new global model on the (IID, held-out) CIFAR-10
   test set and logs `test_accuracy` / `test_loss` (plus AEMA's per-round
   `aema_heterogeneity` / `aema_beta`) for that round.
5. Repeat for `num_rounds` rounds; all four strategies use the *same* client
   partition, model initialization seed, and per-round/per-client local
   training seeds, so differences in the resulting curves are attributable
   to the aggregation strategy itself, not to random variation in data
   splits or initialization.
