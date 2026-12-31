"""Run from the project root with python -m streamlit run streamlit_app.py."""

import pandas as pd
import streamlit as st

from app.inference import MODELS, RANGES, ROOT, load_bundle, predict
from app.inputs import CHOICES, EXAMPLES, LABELS, MEASURES, STATS, SYMPTOMS, TITLES

st.set_page_config(page_title="Disease prediction lab", page_icon="🩺", layout="wide")
st.html(ROOT / "app/style.css")


@st.cache_resource
def cached_bundle(name, modified):
    # Cache the model, never a user's inputs. A replacement file changes the key.
    return load_bundle(name)


def reset_form():
    st.session_state.revision += 1


def draw_form(name):
    """Keep each disease's widget keys and field codes separate."""
    defaults = EXAMPLES[name]
    values = {}
    prefix = f"{name}_{st.session_state.revision}"

    def field(container, key):
        label, default = LABELS[key], defaults[key]
        widget_key = f"{prefix}_{key}"
        if key in CHOICES:
            options = CHOICES[key]
            values[key] = container.selectbox(
                label, list(options), index=list(options).index(default),
                format_func=options.get, key=widget_key,
            )
        else:
            low, high = RANGES[name][key]
            if isinstance(default, int):
                settings = {"min_value": 1, "step": 1}
            else:
                step = 0.1 if key == "oldpeak" else (0.01 if high >= 10 else 0.00001)
                settings = {"min_value": 0.0, "step": step, "format": "%g"}
            values[key] = container.number_input(
                label, value=default, key=widget_key,
                help=f"Observed training range: {low:g}–{high:g}. This is a dataset range.",
                **settings,
            )

    descriptions = {
        "heart": "Edit the example using measurements and test codes from the UCI heart dataset.",
        "diabetes": "Select the symptoms present in the example. Unchecked answers count as No.",
        "breast_cancer": "Use measurements from a digitized breast mass aspirate. Worst means the average of the three largest values.",
    }
    headings = {"heart": "Heart measurements", "diabetes": "Symptom questionnaire",
                "breast_cancer": "Cell nucleus measurements"}
    with st.form(f"form_{prefix}", enter_to_submit=False):
        st.html(f'<div class="card-title">{headings[name]}</div>'
                f'<div class="intro">{descriptions[name]}</div>')
        if name == "heart":
            keys = ("age", "sex", "cp", "trestbps", "chol", "thalach",
                    "fbs", "restecg", "exang", "oldpeak", "slope", "ca", "thal")
            with st.container(key="heart_grid"):
                for column, key in zip(st.columns(len(keys)), keys):
                    field(column, key)
        elif name == "diabetes":
            age, gender = st.columns(2)
            field(age, "age")
            field(gender, "gender")
            st.markdown("**Reported symptoms**")
            columns = st.columns(2)
            for i, (key, label) in enumerate(SYMPTOMS.items()):
                checked = columns[i % 2].checkbox(label, value=defaults[key] == "Yes",
                                                  key=f"{prefix}_{key}")
                values[key] = "Yes" if checked else "No"
        else:
            for measure in MEASURES:
                for i, column in enumerate(st.columns(len(STATS)), start=1):
                    field(column, f"{measure}{i}")

        submit, reset = st.columns([1.5, 1])
        submitted = submit.form_submit_button("Estimate probability", type="primary",
                                              width="stretch", key=f"submit_{name}")
        reset.form_submit_button("Reset example", on_click=reset_form,
                                 width="stretch", key=f"reset_{name}")
    return values, submitted


def show_score(name, bundle, values, submitted, feedback):
    try:
        p, positive, outside = predict(bundle, values)
    except ValueError as error:
        feedback.error(str(error))
        return
    cutoff = bundle["threshold"]
    outcome = {"heart": "heart disease label", "diabetes": "positive diabetes label",
               "breast_cancer": "malignant sample label"}[name]
    source = "Submitted inputs" if submitted else "Synthetic example"
    status = "At or above threshold" if positive else "Below threshold"
    algorithm = "RBF support vector machine" if name == "diabetes" else "Logistic regression"
    # After a long form the main result card can be above the visible area.
    if submitted:
        feedback.info(f"**{TITLES[name]} · {p:.2%}** — {status.lower()} ({cutoff:.2%}). "
                      "This is an educational estimate only.")
    # All HTML interpolations are fixed labels or validated model outputs.
    st.html(f"""
        <section class="panel score">
          <div class="kicker">{source}</div>
          <div class="big">{p:.2%}</div>
          <div>Estimated probability of the {outcome}</div>
          <div class="rail"><div class="fill" style="width:{p*100}%"></div>
            <div class="marker" style="left:{cutoff*100}%"></div></div>
          <div class="between faint"><span>0%</span><span style="color:#ffda90">
            Threshold {cutoff:.2%}</span><span>100%</span></div>
          <div class="rule"></div><div class="result">{status}</div>
          <div class="faint">{algorithm} · Sigmoid calibration</div>
          <div class="faint">Submit changes to refresh the estimate.</div>
        </section>""")
    if outside:
        feedback.warning("Outside the training range: " + ", ".join(outside) +
                         ". The model may be unreliable for this example.")
    with st.expander("How to read this estimate"):
        st.write("The percentage estimates the positive label in the source dataset. "
                 "It does not predict future disease. The gold line is a model cutoff "
                 "chosen on training data to favor recall. The model can miss positive "
                 "cases and flag negative ones.")
        st.write("The result uses the following values. Edits take effect on submission.")
        st.table(pd.DataFrame([
            {"Field": LABELS[k], "Value": str(CHOICES[k][v] if k in CHOICES else v)}
            for k, v in values.items()
        ]).set_index("Field"))


def show_importance(name):
    path = ROOT / "reports/evaluation/importance.csv"
    if not path.is_file():
        st.caption("Feature rankings are unavailable. Restore the Phase 4 importance report.")
        return
    frame = pd.read_csv(path)
    top = frame[frame.dataset == name].nlargest(3, "brier_increase")
    bars = ""
    for row in top.itertuples():
        width = 100 * row.brier_increase / top.brier_increase.max()
        bars += f"""<div class="feature">
            <div class="between"><span>{LABELS[row.feature]}</span><span>+{row.brier_increase:.4f}</span></div>
            <div class="bar"><div style="width:{width}%"></div></div></div>"""
    st.html(f"""<section class="panel"><div class="card-title">Top model inputs</div>
        <div class="small">Average increase in Brier error when each input was shuffled
        during validation. These rankings describe the whole model.</div>{bars}</section>""")


def main():
    st.session_state.setdefault("revision", 0)
    st.html("""<div class="mast">
        <div class="symbol" aria-hidden="true"></div>
        <div><div class="kicker">CodeAlpha &nbsp; / &nbsp; Machine learning</div>
        <h1>Disease prediction lab</h1></div></div>""")
    st.html("""<div class="notice"><strong>Educational use only.</strong>
        This tool does not provide a medical diagnosis or treatment advice.
        Use fictional inputs only. Do not enter personal medical information.</div>""")
    name = st.segmented_control("Select a model", list(TITLES), format_func=TITLES.get,
                                default="heart", required=True, key="condition",
                                label_visibility="collapsed", width="stretch")
    try:
        bundle = cached_bundle(name, (MODELS / f"{name}.joblib").stat().st_mtime_ns)
    except (OSError, ValueError, KeyError, ImportError, EOFError):
        st.error("The calibrated model is unavailable. Restore the matching Phase 4 bundle "
                 "in models/calibrated and install the pinned requirements.")
        return
    left, right = st.columns([1.9, 1], gap="medium")
    with left:
        values, submitted = draw_form(name)
    with right:
        show_score(name, bundle, values, submitted, left)
        show_importance(name)
    st.caption("UCI Machine Learning Repository  ·  " + TITLES[name] +
               "  ·  Each model has its own training data and decision threshold.")


main()
