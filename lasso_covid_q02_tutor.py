import os
import re
import math
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss, confusion_matrix
from sklearn.model_selection import train_test_split

try:
    import anthropic
except Exception:
    anthropic = None

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LASSO COVID Symptoms Tutor — Q2",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS — ChatGPT-style ───────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');
* { font-family: 'Inter', sans-serif; }
.stApp { background: #212121; color: #ececec; }
header[data-testid="stHeader"] { background: transparent; }
div[data-testid="stSidebar"] { background: #171717 !important; }
div[data-testid="stSidebar"] * { color: #ececec !important; }
.chat-container { max-width: 840px; margin: 0 auto; padding: 0 1rem 130px 1rem; }
.msg-user { display:flex; justify-content:flex-end; margin:14px 0; gap:10px; align-items:flex-start; }
.msg-user .bubble { background:#2f2f2f; color:#ececec; padding:12px 16px; border-radius:18px 18px 4px 18px; max-width:75%; font-size:.95rem; line-height:1.6; white-space:pre-wrap; }
.msg-user .avatar { width:34px; height:34px; border-radius:50%; background:#19c37d; display:flex; align-items:center; justify-content:center; font-size:.75rem; font-weight:700; color:white; flex-shrink:0; margin-top:2px; }
.msg-ai { display:flex; justify-content:flex-start; margin:14px 0; gap:10px; align-items:flex-start; }
.msg-ai .bubble { background:#2a2a2a; color:#ececec; padding:14px 18px; border-radius:18px 18px 18px 4px; max-width:88%; font-size:.95rem; line-height:1.7; white-space:pre-wrap; border:1px solid #3a3a3a; }
.msg-ai .avatar { width:34px; height:34px; border-radius:50%; background:linear-gradient(135deg,#ab68ff,#7c3aed); display:flex; align-items:center; justify-content:center; font-size:1rem; flex-shrink:0; margin-top:2px; }
.bubble .formula { background:#1a1a1a; border-radius:8px; padding:10px 14px; margin:8px 0; font-family:'Courier New', monospace; font-size:.88rem; color:#93c5fd; line-height:1.8; display:block; border-left:3px solid #7c3aed; }
.bubble strong { color:#fff; }
.bubble em { color:#c4b5fd; }
.progress-bar-wrap { position:fixed; top:0; left:0; right:0; height:3px; z-index:9999; background:#333; }
.progress-bar-fill { height:100%; background:linear-gradient(90deg,#7c3aed,#19c37d); transition:width .5s ease; }
.top-bar { position:sticky; top:0; background:#212121; border-bottom:1px solid #333; padding:10px 0 8px; margin-bottom:8px; z-index:100; }
.top-bar h2 { text-align:center; font-size:.98rem; font-weight:500; color:#aaa; margin:0; }
.stButton > button { background:#2a2a2a !important; color:#ececec !important; border:1px solid #444 !important; border-radius:20px !important; font-size:.85rem !important; padding:6px 14px !important; font-family:'Inter', sans-serif !important; transition:all .15s !important; }
.stButton > button:hover { background:#3a3a3a !important; border-color:#7c3aed !important; color:white !important; }
.dataframe { color:#ececec !important; }
div[data-testid="stChatMessage"] { background:transparent !important; }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# CLAUDE GRADING WITH RULE-BASED FALLBACK
# ═══════════════════════════════════════════════════════════════
def claude_grade(question: str, student_answer: str, expected_concepts: str):
    """Return correct/partial/incorrect using Claude, or None if unavailable."""
    if anthropic is None or not os.getenv("ANTHROPIC_API_KEY"):
        return None
    try:
        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        prompt = f"""
You are grading a Health Informatics student's causal/ML assignment answer.

Question: {question}
Student answer: {student_answer}
Expected concepts: {expected_concepts}

Grade STRICTLY as one word only:
- correct: all key ideas are present and accurate
- partial: some key ideas are present but incomplete
- incorrect: mostly missing or wrong

Accept equivalent wording. Return only: correct, partial, or incorrect.
"""
        resp = client.messages.create(
            model="claude-3-haiku-20240307",
            max_tokens=10,
            messages=[{"role": "user", "content": prompt}],
        )
        out = resp.content[0].text.strip().lower()
        if out in {"correct", "partial", "incorrect"}:
            return out
    except Exception as e:
        print("Claude grading fallback:", e)
    return None


def contains_all(text, words):
    s = text.lower()
    return all(w.lower() in s for w in words)


def rule_grade(ans, must=None, partial=None):
    s = ans.lower()
    must = must or []
    partial = partial or []
    if all(any(term in s for term in group) for group in must):
        return "correct"
    hits = sum(1 for term in partial if term in s)
    if hits >= max(1, min(3, len(partial)//2)):
        return "partial"
    return "incorrect"


def smart_grade(qkey, ans):
    expected = {
        "q1": "Use PolynomialFeatures with degree=3 and interaction_only=True to create symptom main effects, pairs, and triplets.",
        "q2": "Run LASSO logistic regression using L1 penalty for C values 0.1, 0.01, and 0.001.",
        "q3": "List non-zero coefficients for each C; zero coefficients are removed by LASSO. Coefficients show relative weights.",
        "q4": "Compute McFadden pseudo R-square = 1 - log-likelihood full model / log-likelihood null model for each C.",
        "q5": "Compare symptoms, pairs, and triplets using non-zero coefficients and goodness of fit; stronger regularization smaller C selects fewer predictors.",
    }
    question = {
        "q1": "How do you create symptom pair and triplet interaction terms?",
        "q2": "Which LASSO logistic regressions should be fit?",
        "q3": "What should be reported for non-zero coefficients?",
        "q4": "How do you report McFadden Pseudo R-square?",
        "q5": "How do you interpret whether clusters are more accurate than individual symptoms?",
    }[qkey]
    cg = claude_grade(question, ans, expected[qkey])
    if cg:
        return cg

    s = ans.lower()
    if qkey == "q1":
        return rule_grade(ans, must=[["polynomial", "polynomialfeatures"], ["degree"], ["3"], ["interaction"]], partial=["pair", "triplet", "degree", "interaction", "polynomial"])
    if qkey == "q2":
        ok = all(c in s for c in ["0.1", "0.01", "0.001"]) and any(x in s for x in ["l1", "lasso"])
        return "correct" if ok else ("partial" if any(c in s for c in ["0.1", "0.01", "0.001"]) or "lasso" in s else "incorrect")
    if qkey == "q3":
        return rule_grade(ans, must=[["non-zero", "nonzero", "not zero"], ["coefficient", "weight"]], partial=["coefficient", "weight", "zero", "rank"])
    if qkey == "q4":
        return rule_grade(ans, must=[["mcfadden", "pseudo"], ["log", "likelihood", "ll"]], partial=["mcfadden", "pseudo", "log", "null", "full", "1 -"])
    if qkey == "q5":
        return rule_grade(ans, must=[["compare", "auc", "accuracy", "r-square", "fit"], ["individual", "symptom"], ["pair", "triplet", "cluster"]], partial=["compare", "accuracy", "auc", "individual", "pair", "triplet", "cluster"])
    return "incorrect"

# ═══════════════════════════════════════════════════════════════
# MODELING FUNCTIONS
# ═══════════════════════════════════════════════════════════════
def make_demo_data(n=500, seed=42):
    rng = np.random.default_rng(seed)
    cols = ["fever", "cough", "fatigue", "loss_of_smell", "sore_throat", "headache", "shortness_of_breath"]
    X = pd.DataFrame({c: rng.binomial(1, p, n) for c, p in zip(cols, [0.35,0.45,0.40,0.18,0.30,0.32,0.16])})
    logit = -2.0 + 1.5*X["loss_of_smell"] + 0.8*X["fever"] + 0.7*X["cough"] + 1.0*(X["fever"]*X["cough"]) + 0.8*(X["loss_of_smell"]*X["fatigue"])
    p = 1 / (1 + np.exp(-logit))
    y = rng.binomial(1, p, n)
    df = X.copy()
    df["covid_test_result"] = y
    return df


def mcfadden_pseudo_r2(y_true, proba):
    eps = 1e-15
    y = np.asarray(y_true).astype(float)
    p = np.clip(np.asarray(proba), eps, 1 - eps)
    ll_full = np.sum(y*np.log(p) + (1-y)*np.log(1-p))
    null_p = np.clip(np.mean(y), eps, 1 - eps)
    ll_null = np.sum(y*np.log(null_p) + (1-y)*np.log(1-null_p))
    if ll_null == 0:
        return np.nan
    return 1 - (ll_full / ll_null)


def run_lasso_q2(df, target_col, symptom_cols, test_size=0.25, random_state=42):
    clean = df[symptom_cols + [target_col]].dropna().copy()
    for c in symptom_cols:
        clean[c] = pd.to_numeric(clean[c], errors="coerce")
    clean[target_col] = pd.to_numeric(clean[target_col], errors="coerce")
    clean = clean.dropna()
    X = clean[symptom_cols]
    y = clean[target_col].astype(int)

    stratify = y if y.nunique() == 2 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify)

    poly = PolynomialFeatures(degree=3, interaction_only=True, include_bias=False)
    Xtr_poly = poly.fit_transform(X_train)
    Xte_poly = poly.transform(X_test)
    feature_names = poly.get_feature_names_out(symptom_cols)

    rows = []
    coefs_by_c = {}
    for C in [0.1, 0.01, 0.001]:
        scaler = StandardScaler(with_mean=False)
        Xtr_scaled = scaler.fit_transform(Xtr_poly)
        Xte_scaled = scaler.transform(Xte_poly)
        model = LogisticRegression(penalty="l1", C=C, solver="liblinear", max_iter=5000, random_state=random_state)
        model.fit(Xtr_scaled, y_train)
        prob = model.predict_proba(Xte_scaled)[:, 1]
        pred = (prob >= 0.5).astype(int)
        try:
            auc = roc_auc_score(y_test, prob)
        except Exception:
            auc = np.nan
        acc = accuracy_score(y_test, pred)
        r2 = mcfadden_pseudo_r2(y_test, prob)
        coef = model.coef_.ravel()
        nz = pd.DataFrame({"term": feature_names, "coefficient": coef})
        nz = nz[nz["coefficient"].abs() > 1e-8].copy()
        nz["abs_weight"] = nz["coefficient"].abs()
        nz["term_type"] = nz["term"].apply(lambda x: "individual symptom" if len(x.split()) == 1 else ("pair" if len(x.split()) == 2 else "triplet"))
        nz = nz.sort_values("abs_weight", ascending=False).reset_index(drop=True)
        coefs_by_c[C] = nz
        rows.append({
            "C": C,
            "non_zero_terms": len(nz),
            "accuracy": acc,
            "AUC": auc,
            "McFadden_pseudo_R2": r2,
            "intercept": float(model.intercept_[0]),
        })
    return pd.DataFrame(rows), coefs_by_c

# ═══════════════════════════════════════════════════════════════
# TUTOR CONTENT
# ═══════════════════════════════════════════════════════════════
WELCOME = """👋 Hi! I'm your **LASSO Logistic Regression Tutor — Question 2**.

We will work through this assignment step by step:

<span class='formula'>Goal: Diagnose COVID-19 using symptoms, symptom pairs, and symptom triplets.
Model: LASSO logistic regression
Interactions: PolynomialFeatures(degree=3, interaction_only=True)
C values: 0.1, 0.01, 0.001
Reports: non-zero coefficients + McFadden Pseudo R²</span>

I will not just give students the final answer. I will guide them through the method, check their reasoning, and help them interpret the output.

Type **yes** to begin."""

TEACH = {
    "q1": """**Question 1 — Creating interaction terms**

Before LASSO, we must create features for:
- each individual symptom
- each pair of symptoms
- each triplet of symptoms

Use:
<span class='formula'>PolynomialFeatures(degree=3, interaction_only=True, include_bias=False)</span>

Why this works:
- degree=1 gives individual symptoms
- degree=2 gives symptom pairs
- degree=3 gives symptom triplets
- interaction_only=True avoids squared terms like fever²

What function/settings should we use to create symptom pairs and triplets? 👇""",

    "q2": """**Question 2 — Running LASSO logistic regression**

LASSO logistic regression uses an **L1 penalty**. It shrinks weak coefficients to exactly zero.

For this assignment, run three separate models:
<span class='formula'>C = 0.1
C = 0.01
C = 0.001</span>

Important: Smaller C means stronger regularization, so fewer non-zero terms usually remain.

Which three C values and penalty should be used? 👇""",

    "q3": """**Question 3 — Non-zero coefficients**

After each model, list only terms where coefficient ≠ 0.

These are the selected predictors:
<span class='formula'>positive coefficient → symptom/cluster increases COVID probability
negative coefficient → symptom/cluster decreases COVID probability
larger absolute coefficient → stronger relative weight</span>

You should report individual symptoms, pairs, and triplets separately or label each term type.

What should be listed for each C value? 👇""",

    "q4": """**Question 4 — McFadden Pseudo R-square**

For logistic regression, ordinary R² is not appropriate. Use McFadden Pseudo R²:

<span class='formula'>McFadden R² = 1 - (LL_model / LL_null)</span>

Where:
- LL_model = log-likelihood of the fitted LASSO model
- LL_null = log-likelihood of the intercept-only model

Report this value for C = 0.1, 0.01, and 0.001.

How is McFadden Pseudo R² calculated and reported? 👇""",

    "q5": """**Question 5 — Interpreting clusters vs individual symptoms**

Now compare the results:
- Do individual symptoms dominate?
- Do pairs or triplets remain non-zero?
- Which C gives the best goodness of fit?
- Do interactions improve model fit compared with individual symptoms alone?

A careful conclusion should say whether symptom clusters are more informative than individual symptoms based on coefficients and fit metrics.

How would you decide whether clusters are more accurate than individual symptoms? 👇""",
}

FEEDBACK = {
    "q1": {
        "correct": "✅ Correct. Use `PolynomialFeatures(degree=3, interaction_only=True, include_bias=False)` to create individual symptoms, pairs, and triplets.",
        "partial": "⚠️ Almost. You mentioned interactions, but be specific: use `PolynomialFeatures`, degree 3, and `interaction_only=True`.",
        "incorrect": "❌ Not quite. The key step is `PolynomialFeatures(degree=3, interaction_only=True, include_bias=False)`.",
    },
    "q2": {
        "correct": "✅ Correct. Run LASSO logistic regression with L1 penalty for C = 0.1, 0.01, and 0.001.",
        "partial": "⚠️ Close. Make sure you include all three C values: 0.1, 0.01, and 0.001, using L1/LASSO logistic regression.",
        "incorrect": "❌ The assignment requires LASSO logistic regression with C values 0.1, 0.01, and 0.001.",
    },
    "q3": {
        "correct": "✅ Correct. For each C, list all non-zero coefficients and interpret their relative weights using absolute coefficient size.",
        "partial": "⚠️ Almost. Remember to list only non-zero coefficients for each C and explain relative weight by coefficient magnitude.",
        "incorrect": "❌ You need to report terms with coefficients not equal to zero for each C value.",
    },
    "q4": {
        "correct": "✅ Correct. McFadden Pseudo R² is 1 - LL_model / LL_null, reported separately for each C value.",
        "partial": "⚠️ Good start. Include the formula and report it separately for C = 0.1, 0.01, and 0.001.",
        "incorrect": "❌ Use McFadden Pseudo R² = 1 - (LL_model / LL_null).",
    },
    "q5": {
        "correct": "✅ Correct. Compare individual, pair, and triplet non-zero terms plus model fit metrics to decide whether clusters improve diagnosis.",
        "partial": "⚠️ Almost. You need both coefficient interpretation and goodness-of-fit comparison.",
        "incorrect": "❌ Compare non-zero terms and goodness-of-fit metrics to decide whether clusters are more accurate.",
    },
}

STAGE_ORDER = ["welcome", "q1_ask", "q2_ask", "q3_ask", "q4_ask", "q5_ask", "done"]
STAGE_LABELS = {
    "welcome": "Introduction",
    "q1_ask": "Q1 — Polynomial interaction terms",
    "q2_ask": "Q2 — LASSO C hyperparameters",
    "q3_ask": "Q3 — Non-zero coefficients",
    "q4_ask": "Q4 — McFadden Pseudo R²",
    "q5_ask": "Q5 — Clusters vs individual symptoms",
    "done": "Complete",
}

for k, v in {"messages": [], "stage": "welcome", "grades": {}, "initialized": False, "awaiting_next": False}.items():
    if k not in st.session_state:
        st.session_state[k] = v


def add_ai(text):
    st.session_state.messages.append({"role": "ai", "content": text})


def add_user(text):
    st.session_state.messages.append({"role": "user", "content": text})

if not st.session_state.initialized:
    add_ai(WELCOME)
    st.session_state.initialized = True

NEXT_WORDS = {"next", "yes", "ok", "sure", "continue", "ready", "go", "done", "move on", "proceed"}


def final_summary():
    g = st.session_state.grades
    icons = {"correct": "✅", "partial": "⚠️", "incorrect": "❌", "": "⬜"}
    rows = [
        ("Q1", "PolynomialFeatures degree=3 interaction_only=True", g.get("q1", "")),
        ("Q2", "LASSO logistic regression with C = 0.1, 0.01, 0.001", g.get("q2", "")),
        ("Q3", "List non-zero coefficients for each C", g.get("q3", "")),
        ("Q4", "Report McFadden Pseudo R² for each C", g.get("q4", "")),
        ("Q5", "Compare clusters vs individual symptoms", g.get("q5", "")),
    ]
    correct = sum(1 for _, _, gr in rows if gr == "correct")
    partial = sum(1 for _, _, gr in rows if gr == "partial")
    score = int(((correct + 0.5 * partial) / 5) * 100)
    body = "\n".join([f"{icons.get(gr, '⬜')} {q} — {desc}" for q, desc, gr in rows])
    return f"""🎓 **Assignment Complete — Q2 Tutor Summary**

{body}

**Score:** {correct}/5 correct — {score}%

**Final model checklist:**
1. Select symptom columns and COVID test result target.
2. Create interactions using `PolynomialFeatures(degree=3, interaction_only=True, include_bias=False)`.
3. Fit LASSO logistic regression with L1 penalty for C = 0.1, 0.01, and 0.001.
4. Report non-zero coefficients for each C.
5. Report McFadden Pseudo R² for each C.
6. Conclude whether individual symptoms, pairs, or triplets provide stronger diagnostic value.

Type **restart** to try again."""


def handle_input(raw):
    txt = raw.strip()
    if not txt:
        return
    add_user(txt)
    s = st.session_state.stage
    low = txt.lower()

    if "restart" in low:
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

    if s == "welcome":
        add_ai(TEACH["q1"])
        st.session_state.stage = "q1_ask"
        return

    if any(w in low for w in ["hint", "help", "explain", "stuck"]):
        hints = {
            "q1_ask": "Hint: Use `PolynomialFeatures(degree=3, interaction_only=True, include_bias=False)`.",
            "q2_ask": "Hint: Use `LogisticRegression(penalty='l1', solver='liblinear')` and run C = 0.1, 0.01, 0.001.",
            "q3_ask": "Hint: Filter coefficients where absolute value is greater than 0, then sort by absolute coefficient size.",
            "q4_ask": "Hint: McFadden R² = 1 - LL_model / LL_null.",
            "q5_ask": "Hint: Compare non-zero individual/pair/triplet terms and fit metrics such as McFadden R², AUC, and accuracy.",
        }
        add_ai(hints.get(s, "Type next to continue."))
        return

    if any(w in low for w in NEXT_WORDS) and st.session_state.awaiting_next:
        st.session_state.awaiting_next = False
        transitions = {
            "q1_ask": ("q2_ask", TEACH["q2"]),
            "q2_ask": ("q3_ask", TEACH["q3"]),
            "q3_ask": ("q4_ask", TEACH["q4"]),
            "q4_ask": ("q5_ask", TEACH["q5"]),
            "q5_ask": ("done", final_summary()),
        }
        if s in transitions:
            new_stage, msg = transitions[s]
            add_ai(msg)
            st.session_state.stage = new_stage
        return

    q_map = {
        "q1_ask": "q1",
        "q2_ask": "q2",
        "q3_ask": "q3",
        "q4_ask": "q4",
        "q5_ask": "q5",
    }
    if s in q_map:
        qkey = q_map[s]
        grade = smart_grade(qkey, txt)
        st.session_state.grades[qkey] = grade
        add_ai(FEEDBACK[qkey][grade] + "\n\nType **next** to continue, or try again.")
        st.session_state.awaiting_next = True
        return

    if s == "done":
        add_ai("Type **restart** to start over, or use the sidebar model runner to test your dataset.")

# ═══════════════════════════════════════════════════════════════
# SIDEBAR MODEL RUNNER
# ═══════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("Q2 Model Runner")
    st.caption("Upload a CSV or use demo data to generate non-zero coefficients and McFadden Pseudo R².")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
    else:
        df = make_demo_data()
        st.info("Using demo symptom dataset. Upload your CSV for real assignment results.")

    st.write("Preview")
    st.dataframe(df.head(5), use_container_width=True)

    target_guess = "covid_test_result" if "covid_test_result" in df.columns else df.columns[-1]
    target_col = st.selectbox("Target column", options=list(df.columns), index=list(df.columns).index(target_guess))
    symptom_default = [c for c in df.columns if c != target_col]
    symptom_cols = st.multiselect("Symptom columns", options=[c for c in df.columns if c != target_col], default=symptom_default[:min(8, len(symptom_default))])
    run_btn = st.button("Run LASSO Q2")

# ═══════════════════════════════════════════════════════════════
# RENDER CHAT UI
# ═══════════════════════════════════════════════════════════════
idx = STAGE_ORDER.index(st.session_state.stage) if st.session_state.stage in STAGE_ORDER else 0
pct = int((idx / (len(STAGE_ORDER)-1)) * 100)
st.markdown(f'<div class="progress-bar-wrap"><div class="progress-bar-fill" style="width:{pct}%"></div></div>', unsafe_allow_html=True)
st.markdown(f'<div class="top-bar"><h2>🎓 LASSO COVID Symptoms Tutor — Q2 · {STAGE_LABELS.get(st.session_state.stage, "")}</h2></div>', unsafe_allow_html=True)

if run_btn:
    if len(symptom_cols) < 3:
        st.error("Select at least 3 symptom columns to create triplets.")
    else:
        try:
            metrics, coefs_by_c = run_lasso_q2(df, target_col, symptom_cols)
            st.subheader("Model Results for C = 0.1, 0.01, 0.001")
            st.dataframe(metrics, use_container_width=True)
            for C, table in coefs_by_c.items():
                st.markdown(f"### Non-zero coefficients for C = {C}")
                if table.empty:
                    st.warning("No non-zero coefficients selected for this C.")
                else:
                    st.dataframe(table, use_container_width=True)
        except Exception as e:
            st.error(f"Could not run model: {e}")

st.markdown('<div class="chat-container">', unsafe_allow_html=True)
for msg in st.session_state.messages:
    if msg["role"] == "ai":
        st.markdown(f'<div class="msg-ai"><div class="avatar">🎓</div><div class="bubble">{msg["content"]}</div></div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="msg-user"><div class="bubble">{msg["content"]}</div><div class="avatar">You</div></div>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

cols = st.columns([1, 1, 1, 4])
s = st.session_state.stage
if s == "welcome":
    with cols[0]:
        if st.button("▶️ Begin"):
            handle_input("yes"); st.rerun()
elif s in {"q1_ask", "q2_ask", "q3_ask", "q4_ask", "q5_ask"}:
    with cols[0]:
        if st.button("💡 Hint"):
            handle_input("hint"); st.rerun()
    with cols[1]:
        if st.button("⏭️ Next"):
            handle_input("next"); st.rerun()
elif s == "done":
    with cols[0]:
        if st.button("🔄 Restart"):
            handle_input("restart"); st.rerun()

user_input = st.chat_input("Type your answer here…")
if user_input:
    handle_input(user_input)
    st.rerun()
