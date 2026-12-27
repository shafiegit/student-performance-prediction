"""Student-facing local application. Run from the repository root."""
import sys
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import MODELS, REPORTS, FIG
from src.model import BANDS, PRIMARY, profile, score

st.set_page_config(page_title="Student Performance Prediction", layout="wide",
                   page_icon="🎓", initial_sidebar_state="collapsed")
st.markdown("""<style>
.block-container{max-width:1140px;padding-top:3.8rem;padding-bottom:2rem}
[data-testid="stForm"],[data-testid="stVerticalBlockBorderWrapper"]{background:white}
h1{letter-spacing:-1.4px}
.kicker{font-size:12px;letter-spacing:2px;font-weight:750;color:#08796f}
.score{background:#142e4b;color:white;border-radius:16px;padding:22px 26px;margin-bottom:4px}
.score strong{font-size:48px;line-height:1.35;letter-spacing:-1px}
.score small{color:#b8e8df;font-weight:600}
.line{display:grid;grid-template-columns:96px 1fr 54px;align-items:center;gap:12px;
font-size:14px;margin:12px 0}.track{height:10px;border-radius:9px;background:#dfe7f0}
.line b{text-align:right}.bar{height:100%;border-radius:9px}
</style><div class="kicker">EDUCATION &nbsp; / &nbsp; REGRESSION LAB</div>""", unsafe_allow_html=True)
st.title("Student Performance Prediction")
st.write("Estimate a Portuguese course grade out of 100. The final grade is a proxy for exam performance.")
path = MODELS / "linear_regression.joblib"
if not path.exists():
    st.error("Run python train.py first.")
    st.stop()


@st.cache_resource
def load_model(modified):
    return joblib.load(path)


model = load_model(path.stat().st_mtime_ns)
metrics = pd.read_csv(REPORTS / "metrics.csv", index_col=0)
estimate, report = st.tabs(["Score estimator", "Model comparison"])
with estimate:
    left, right = st.columns([1, 1.12], gap="large")
    with left, st.form("inputs"):
        st.subheader("Student details")
        hours = st.number_input("Average study hours per day", 0., 24., 1., .25)
        a, b = st.columns(2)
        rate = a.number_input("Attendance (%)", 0., 100., 95., .5)
        count = b.number_input("Scheduled sessions", 1, 10000, 100,
                               help="Use the total number of sessions covered by the attendance rate.")
        a, b = st.columns(2)
        g1 = a.number_input("Period 1 score", 0., 100., 70., 1.)
        g2 = b.number_input("Period 2 score", 0., 100., 75., 1.)
        st.caption("Enter both prior scores on a 0–100 scale. The starting values are an example.")
        submit = st.form_submit_button("Predict", type="primary", width="stretch")
    with right:
        if submit:
            try:
                row = profile(hours, rate, count, g1, g2)
                value = float(score(model, row)[0])
                band, missed = int(row.study_band.iloc[0]), int(row.absences.iloc[0])
                st.markdown(f"""<div class="score"><small>ESTIMATED FINAL GRADE</small><br>
                <strong>{value:.1f}</strong> / 100<br>Linear Regression · {value-g2:+.1f} points vs period 2</div>""",
                            unsafe_allow_html=True)
                bars = ""
                for label, v, color in [("Attendance", rate, "#849bb6"), ("Period 1", g1, "#52769c"),
                                        ("Period 2", g2, "#52769c"), ("Prediction", value, "#08796f")]:
                    unit = "%" if label == "Attendance" else ""
                    bars += f"""<div class="line"><span>{label}</span><div class="track">
                    <div class="bar" style="width:{v}%;background:{color}"></div></div>
                    <b>{v:.1f}{unit}</b></div>"""
                st.markdown(bars, unsafe_allow_html=True)
                st.write(f"**{hours*7:g} study hours/week** · {BANDS[band-1]} h band · "
                         f"**{missed}** estimated absences")
                st.write(f"Period 2 has the strongest link to the final grade. Its score of {g2:g} "
                         f"contributes {model[-1].coef_[-1]*g2:.1f} points before the intercept "
                         "and the other inputs are added.")
                st.caption(f"Average absolute test error: {metrics.loc[PRIMARY, 'MAE']:.2f} points. "
                           "This is an average, not a guarantee for one student.")
                if missed > 32 or not 20 <= g1 <= 90 or g2 > 95:
                    st.warning("Some inputs are outside the training range. Treat this estimate cautiously.")
            except ValueError as error:
                st.error(str(error))
        else:
            st.markdown('<div class="score"><small>ESTIMATED FINAL GRADE</small><br>'
                        '<strong>—</strong> / 100<br>Complete the form and select Predict.</div>',
                        unsafe_allow_html=True)
            st.subheader("How the estimate works")
            st.write("Your daily study time is converted to a weekly band. Attendance and scheduled "
                     "sessions determine the estimated number of absences.")
            st.write("The model combines these values with grades from two earlier periods. "
                     "Use the result for reflection, not for grading or admissions.")
        st.caption("Results reflect the last submitted form. Select Predict again after editing.")
with report:
    st.subheader("Held-out results")
    st.dataframe(metrics[["MAE", "MSE", "RMSE", "R2"]].round(4), width="stretch")
    st.image(str(FIG / "models.png"), width=740)
    st.write("Lower errors are better. Higher R² means less residual variation relative to "
             "predicting the test mean. Last grade alone achieved MAE 3.71 and RMSE 6.50.")
st.caption("[UCI Student Performance](https://doi.org/10.24432/C5TG7T) · P. Cortez · CC BY 4.0 · "
           "No names or student identifiers required.")
