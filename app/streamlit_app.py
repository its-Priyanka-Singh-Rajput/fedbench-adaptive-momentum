"""
app/streamlit_app.py
---------------------
Interactive results explorer for the FedBench benchmark. Reads the JSON
results file produced by `src/benchmark.py` (results/benchmark_results.json
by default) and renders:
  - The experimental configuration used for the run.
  - The client non-IID label distribution (per-client class histogram).
  - Convergence curves (test accuracy / test loss vs. round) for all four
    aggregators, overlaid for direct comparison.
  - A final-round summary table.
  - For AEMA specifically: the per-round adaptive momentum (beta) and
    heterogeneity score, to show the mechanism in action.

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import os
import sys

import pandas as pd
import streamlit as st

# Allow running via `streamlit run app/streamlit_app.py` from the project root.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))

STRATEGY_LABELS = {
    "fedavg": "FedAvg",
    "fedprox": "FedProx",
    "scaffold": "SCAFFOLD",
    "aema": "AEMA (ours)",
}


def list_result_files():
    if not os.path.isdir(RESULTS_DIR):
        return []
    return sorted(f for f in os.listdir(RESULTS_DIR) if f.endswith(".json"))


def load_results(path):
    with open(path) as f:
        return json.load(f)


def main():
    st.set_page_config(page_title="FedBench: Adaptive-Momentum FL Benchmark", layout="wide")
    st.title("FedBench: Adaptive-Momentum Federated Aggregation Benchmark")
    st.caption(
        "Comparing FedAvg, FedProx, SCAFFOLD, and a custom Adaptive Exponential "
        "Moving-Average (AEMA) aggregator under non-IID client data."
    )

    files = list_result_files()
    if not files:
        st.warning(
            f"No results found in `{RESULTS_DIR}`. Run `python -m src.benchmark` "
            "first to generate results."
        )
        st.stop()

    default_idx = files.index("benchmark_results.json") if "benchmark_results.json" in files else 0
    selected_file = st.sidebar.selectbox("Results file", files, index=default_idx)
    results = load_results(os.path.join(RESULTS_DIR, selected_file))

    config = results["config"]
    history = results["history"]
    timing = results.get("timing_seconds", {})

    # --- Sidebar: config summary ---
    st.sidebar.header("Experiment configuration")
    for k, v in config.items():
        if k == "strategies":
            continue
        st.sidebar.write(f"**{k}**: {v}")

    if not config.get("used_real_cifar10", True):
        st.warning(
            "This run used the SYNTHETIC fallback dataset (CIFAR-10 download was "
            "unavailable), not real CIFAR-10. Numbers below are a pipeline "
            "validation only, not real-image results. See README for details."
        )

    strategies = [s for s in config["strategies"] if s in history]

    # --- Convergence curves ---
    st.header("Convergence curves")
    col1, col2 = st.columns(2)

    acc_df = pd.DataFrame({
        STRATEGY_LABELS.get(s, s): [r["test_accuracy"] for r in history[s]]
        for s in strategies
    })
    acc_df.index = [r["round"] for r in history[strategies[0]]]
    acc_df.index.name = "round"

    loss_df = pd.DataFrame({
        STRATEGY_LABELS.get(s, s): [r["test_loss"] for r in history[s]]
        for s in strategies
    })
    loss_df.index = [r["round"] for r in history[strategies[0]]]
    loss_df.index.name = "round"

    with col1:
        st.subheader("Test accuracy vs. round")
        st.line_chart(acc_df)
    with col2:
        st.subheader("Test loss vs. round")
        st.line_chart(loss_df)

    # --- Final-round summary table ---
    st.header("Final-round summary")
    summary_rows = []
    for s in strategies:
        final = history[s][-1]
        best_acc = max(r["test_accuracy"] for r in history[s])
        summary_rows.append({
            "Aggregator": STRATEGY_LABELS.get(s, s),
            "Final test accuracy": f"{final['test_accuracy']:.4f}",
            "Best test accuracy": f"{best_acc:.4f}",
            "Final test loss": f"{final['test_loss']:.4f}",
            "Wall-clock (s)": f"{timing.get(s, float('nan')):.1f}",
        })
    st.table(pd.DataFrame(summary_rows).set_index("Aggregator"))

    # --- AEMA mechanism detail ---
    if "aema" in history and "aema_beta" in history["aema"][0]:
        st.header("AEMA: adaptive momentum in action")
        st.write(
            "Each round, AEMA measures how much client updates disagree "
            "(heterogeneity) and maps that to a momentum coefficient beta. "
            "Higher heterogeneity -> higher beta -> more weight on the running "
            "historical average; lower heterogeneity -> lower beta -> more "
            "weight on the fresh round average."
        )
        aema_df = pd.DataFrame({
            "round": [r["round"] for r in history["aema"]],
            "heterogeneity": [r["aema_heterogeneity"] for r in history["aema"]],
            "beta (momentum)": [r["aema_beta"] for r in history["aema"]],
        }).set_index("round")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Round-wise client heterogeneity")
            st.line_chart(aema_df[["heterogeneity"]])
        with c2:
            st.subheader("Round-wise adaptive momentum (beta)")
            st.line_chart(aema_df[["beta (momentum)"]])

    # --- Client non-IID label distribution ---
    if "client_label_counts" in results:
        st.header("Client non-IID label distribution")
        st.write(
            f"Non-IID score for this partition (0 = fully non-IID / single-class "
            f"clients, 1 = perfectly IID / uniform): "
            f"**{config.get('non_iid_score', float('nan')):.4f}**"
        )
        counts = results["client_label_counts"]
        label_df = pd.DataFrame(
            counts,
            columns=[f"class {i}" for i in range(len(counts[0]))],
            index=[f"client {i}" for i in range(len(counts))],
        )
        st.bar_chart(label_df)
        with st.expander("Raw per-client label counts"):
            st.dataframe(label_df)

    # --- Raw data ---
    with st.expander("Raw per-round results (all strategies)"):
        for s in strategies:
            st.subheader(STRATEGY_LABELS.get(s, s))
            st.dataframe(pd.DataFrame(history[s]))


if __name__ == "__main__":
    main()
