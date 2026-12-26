"""Read-only viewer for local experiment outputs. Run with streamlit run dashboard.py."""
import json
import os
from pathlib import Path
import re

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Imaging Lab · Experiments", layout="wide")
example = Path(__file__).parent / "examples" / "cpu"
root = Path(os.environ.get("EXPERIMENT_ROOT", "outputs"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def runs():
    paths = {"Current run": root}
    if root.is_dir():
        for path in sorted(root.glob("*/run_config.json")):
            paths[f"Run · {path.parent.name}"] = path.parent
    paths["Example · CPU"] = example
    return paths


def loss_chart(frame):
    data = frame.melt("epoch", ["train_loss", "val_loss"], "series", "loss")
    data["series"] = data.series.map({"train_loss": "Training", "val_loss": "Validation"})
    chart = alt.Chart(data).mark_line(point=len(frame) <= 40).encode(
        x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("loss:Q", title="Loss", scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", title=None, scale=alt.Scale(
            domain=["Training", "Validation"], range=["#16867c", "#dc6843"])),
        tooltip=["epoch:Q", "series:N", alt.Tooltip("loss:Q", format=".6f")],
    ).properties(height=315).interactive()
    st.altair_chart(chart, width="stretch")


def show_run(path):
    history = path / "history.json"
    if not history.exists():
        st.info("Waiting for the first completed epoch. Start training or select the CPU example.")
        return
    config = read(path / "run_config.json")
    frame = pd.DataFrame(read(history))
    best = frame.loc[frame.val_loss.idxmin()]
    last = frame.iloc[-1]
    st.caption(f"{config['trainer']}   /   {config['device'].upper()}   /   "
               f"{config['image_size']} × {config['image_size']} px   /   Seed {config['seed']}")
    cols = st.columns(4)
    for col, name, value in zip(cols, ["Epoch", "Training loss", "Validation loss", "Best validation"],
                                [f"{int(last.epoch)} / {config['epochs']}", f"{last.train_loss:.4f}",
                                 f"{last.val_loss:.4f}", f"{best.val_loss:.4f} · E{int(best.epoch)}"]):
        col.metric(name, value, border=True)
    with st.container(border=True):
        st.subheader("Learning curves")
        first, final = int(frame.epoch.min()), int(last.epoch)
        if first < final:
            first, final = st.select_slider("Epoch range", options=frame.epoch.tolist(),
                                            value=(first, final))
        loss_chart(frame[frame.epoch.between(first, final)])
        st.caption("Lower loss is better. Drag to pan or scroll to zoom.")
    results, snapshots, records = st.tabs(["Held-out scores", "Snapshots", "Run data"])
    with results:
        summary = path / "test/summary.json"
        if summary.is_file():
            report = read(summary)
            if (report.get("split") != config["splits"]["test"]
                    or report.get("best_epoch") != int(best.epoch)
                    or report.get("seed") != config["seed"]):
                st.warning("This test report does not match the selected run.")
            else:
                st.caption(f"{report['pairs']} image pairs · Best checkpoint at epoch {report['best_epoch']}")
                for col, key in zip(st.columns(3), ["pcc", "ssim", "psnr_db"]):
                    entry = report[key]
                    value = entry["mean"]
                    sd = entry.get("sample_sd")
                    finite = entry.get("finite_count")
                    if value is None:
                        display = "—"
                    elif sd is None:
                        display = f"{value:.4f}"
                    else:
                        display = f"{value:.4f} ± {sd:.4f}"
                    with col:
                        st.metric(key.upper().replace("_", " "), display, border=True)
                        if finite is not None:
                            st.caption(f"n = {finite} finite")
                scores = path / "test/scores.csv"
                if scores.exists():
                    st.download_button("Download test scores", scores.read_bytes(), "scores.csv")
        else:
            st.info("No test report for this run. Use --evaluate-test for a final assessment.")
    with snapshots:
        def _epoch_key(p: Path) -> tuple[int, str]:
            match = re.search(r"results_epoch_(\d+)\.png$", p.name)
            return (int(match.group(1)), p.name) if match else (0, p.name)

        images = sorted(path.glob("results_epoch_*.png"), key=_epoch_key)
        images += [path / name for name in ("training_results.png", "full_pipeline_demo.png")
                   if (path / name).exists()]
        if images:
            chosen = st.selectbox("Saved figure", images, index=len(images)-1, format_func=lambda p: p.name)
            st.image(str(chosen), width="stretch")
        else:
            st.caption("No saved figures yet.")
    with records:
        st.download_button("Download history", frame.to_csv(index=False), "history.csv")
        st.dataframe(frame, hide_index=True, width="stretch")
        with st.expander("Experiment settings"):
            st.json(config)


st.caption("NEUROMORPHIC ENCRYPTION    /    RESEARCH")
st.title("Experiment monitor")
options = runs()
left, right = st.columns([3, 1])
selected = left.selectbox("Experiment", options.keys(),
                          index=0 if (root / "run_config.json").exists() else len(options)-1)
path = options[selected]
live = right.toggle("Refresh every 5 s", value=False, disabled=path == example)
if path == example:
    st.caption("Recorded example · 30 epochs on synthetic images at reduced resolution.")


@st.fragment(run_every=5 if live and path != example else None)
def monitor():
    try:
        show_run(path)
    except (OSError, ValueError, KeyError, AttributeError, TypeError, IndexError):
        st.warning("Run files are incomplete or unreadable. Check the output directory and refresh.")


monitor()
