"""Local Streamlit interface; pasted text is never written to disk."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from matcher.features import keyword_details, keyword_scores

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
st.set_page_config(page_title="FitLens · Resume & Job Matching", page_icon="🔎", layout="wide")


@st.cache_resource
def load_bundle(modified):
    return joblib.load(ARTIFACTS / "model.joblib")


st.caption("FITLENS / NLP RESEARCH PROJECT")
st.title("Find the fit in your next opportunity.")
st.write("Compare your resume with a job description using text patterns learned from labelled resume–job pairs.")
st.info("Results are estimates, not eligibility decisions. Text matching cannot reliably assess experience, education equivalence, or every job requirement.")
model_path = ARTIFACTS / "model.joblib"
if not model_path.exists():
    st.warning("Train the models once to get started.")
    st.code("python train.py --max-samples 12000\npython -m streamlit run app.py", language="bash")
    st.stop()
try:
    bundle = load_bundle(model_path.stat().st_mtime_ns)
except Exception as exc:
    st.error(f"Could not load the trained model ({type(exc).__name__}). Retrain it with the installed dependencies.")
    st.stop()
report = bundle["report"]
match_tab, evaluation_tab, about_tab = st.tabs(["Compare a job", "Model evaluation", "About the project"])

with match_tab:
    st.caption("Paste plain text. Inputs are processed on the app server and are not saved by this application.")
    st.caption("For a hosted deployment, your text is sent to its server. Remove personal contact details before pasting.")
    with st.form("match"):
        left, right = st.columns(2)
        with left:
            resume = st.text_area("Your resume", height=300, max_chars=50000,
                placeholder="Paste your skills, education, and work experience…")
        with right:
            jd = st.text_area("Job description", height=300, max_chars=50000,
                placeholder="Paste the responsibilities and requirements…")
        names = list(bundle["models"])
        choice = st.selectbox("Prediction model", names, index=names.index(report["selected_model"]))
        submitted = st.form_submit_button("Analyze match", type="primary")
    if submitted:
        if len(resume.strip()) < 20 or len(jd.strip()) < 20:
            st.warning("Please enter at least 20 characters in both fields.")
        else:
            frame = pd.DataFrame([{"resume": resume, "jd": jd}])
            with st.spinner("Comparing text patterns…"):
                features = bundle["features"].transform(frame)
                score = float(bundle["models"][choice].predict_proba(features)[0, 1])
            threshold = report["models"][choice]["threshold"]
            good = score >= threshold
            st.subheader("Good Match" if good else "Bad Match")
            st.write("The model found text patterns associated with " + ("Good Fit" if good else "No Fit") + " examples in its training data.")
            a, b, c = st.columns(3)
            a.metric("Good Match model score", f"{score:.1%}")
            b.metric("Decision threshold", f"{threshold:.1%}")
            c.metric("Job keyword coverage", f"{keyword_scores(frame)[0]:.1%}")
            st.caption("The model score is uncalibrated and is not your probability of being hired. Thresholds are selected using validation F1.")
            if abs(score - threshold) < 0.1:
                st.warning("This score is close to the decision threshold. Small wording changes could change the result.")
            shared, missing = keyword_details(resume, jd)
            a, b = st.columns(2)
            a.markdown("**Shared job keywords**")
            a.write(", ".join(shared[:45]) or "No shared keywords found.")
            b.markdown("**Job keywords absent from the resume**")
            b.write(", ".join(missing[:45]) or "All extracted job keywords appear in the resume.")
            st.caption("Keyword lists show literal word overlap, not verified skills, missing qualifications, or model explanations. Synonyms and context may be missed.")
            comparison = []
            for name, model in bundle["models"].items():
                value = float(model.predict_proba(features)[0, 1])
                comparison.append({"Model": name, "Result": "Good Match" if value >= report["models"][name]["threshold"] else "Bad Match", "Score": value})
            baseline = float(keyword_scores(frame)[0])
            comparison.append({"Model": "Keyword baseline", "Result": "Good Match" if baseline >= report["models"]["Keyword baseline"]["threshold"] else "Bad Match", "Score": baseline})
            with st.expander("Compare all three approaches"):
                st.dataframe(pd.DataFrame(comparison), hide_index=True, width="stretch")
                st.caption("Baseline score is keyword coverage; scores across approaches are not directly comparable.")
with evaluation_tab:
    st.subheader("Held-out test performance")
    st.write(f"Selected model: **{report['selected_model']}**, selected by validation F1.")
    rows = [{"Model": name, **{key: item["test"][key] for key in ["accuracy", "precision", "recall", "f1"]}}
            for name, item in report["models"].items()]
    st.dataframe(pd.DataFrame(rows).set_index("Model").style.format("{:.3f}"), width="stretch")
    st.caption("Good Match is the positive class. Precision measures how often predicted matches are labelled Good Fit; recall measures how many labelled Good Fit pairs are found.")
    if (ARTIFACTS / "confusion_matrices.png").exists():
        st.image(str(ARTIFACTS / "confusion_matrices.png"), caption="Rows: true labels. Columns: predicted labels.")
    st.write(report["split_strategy"])
    st.dataframe(pd.DataFrame(report["partitions"]).T, width="stretch")
    st.caption(f"{report['job_overlap_train_test']} job descriptions recur in training and test. Evaluation measures generalization to unseen resumes, not necessarily unseen jobs.")
    error_path = ARTIFACTS / "errors.csv"
    if error_path.exists():
        with st.expander("Inspect false positives and false negatives"):
            errors = pd.read_csv(error_path)
            selected = st.selectbox("Approach", list(report["models"]), key="error_model")
            st.caption("Up to ten examples per error type per approach. These are public dataset examples, not your pasted text.")
            st.dataframe(errors.loc[errors.model == selected, ["error_type", "label", "score", "resume", "jd"]], hide_index=True)
    st.download_button("Download evaluation metrics", json.dumps(report, indent=2), file_name="metrics.json", mime="application/json")
with about_tab:
    st.subheader("How it works")
    st.write("English text is converted to TF-IDF features. Both classifiers receive document features, shared-term products, absolute differences, cosine similarity, and keyword coverage. A simple keyword-coverage baseline provides a comparison.")
    st.write("Only Good Fit and No Fit labels are used. Potential Fit examples are excluded. Empty texts, repeated pairs, and contradictory duplicate labels are removed before splitting.")
    st.markdown("Source: [Resume–Job Fit Dataset (Merged)](https://huggingface.co/datasets/med2425/resume-job-fit-merged-v1)")
    st.write("Some source labels and examples are AI generated. Evaluation measures agreement with the source labels, which have not been independently verified.")
    st.write("Limitations include synthetic-label bias, English-only features, repeated job descriptions, and sensitivity to wording. No fairness validation or probability calibration has been performed. Use this tool to support your own review of a job posting.")
    st.json(report["data"])
