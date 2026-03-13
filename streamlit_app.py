import streamlit as st
import pickle
import os

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="TruthLens AI",
    page_icon="🧠",
    layout="centered"
)

# ─────────────────────────────────────────────
# CSS  –  keeps original TruthLens glass design
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(120deg, #0f172a, #1e3a8a, #6366f1);
    background-size: 400% 400%;
    animation: gradientMove 20s ease infinite;
}
@keyframes gradientMove {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

.title-text  { text-align:center; color:white; font-size:46px; font-weight:700; margin-bottom:4px; }
.sub-text    { text-align:center; color:#cbd5f5; font-size:14px; margin-bottom:28px; }

.glass-card  {
    background: rgba(255,255,255,0.08);
    backdrop-filter: blur(20px);
    border-radius: 18px;
    border: 1px solid rgba(255,255,255,0.15);
    box-shadow: 0 20px 60px rgba(0,0,0,0.5);
    padding: 30px 35px;
    margin-bottom: 20px;
}

.result-fake { color:#ef4444; font-size:28px; font-weight:700; }
.result-real { color:#22c55e; font-size:28px; font-weight:700; }

.detail-box {
    background: rgba(0,0,0,0.4);
    border-radius: 12px;
    padding: 20px 24px;
    color: white;
    margin-top: 14px;
    line-height: 2;
    font-size: 15px;
}
.detail-box b { color: #a5b4fc; }

.meter-wrap  { background:#1e293b; border-radius:10px; height:18px; overflow:hidden; margin:12px 0; }
.meter-red   { height:100%; border-radius:10px; background:#ef4444; }
.meter-amber { height:100%; border-radius:10px; background:#f59e0b; }
.meter-green { height:100%; border-radius:10px; background:#22c55e; }

.history-item {
    background: rgba(255,255,255,0.08);
    border-radius:8px; padding:10px 14px;
    margin-bottom:8px; color:white; font-size:13px;
}

/* Streamlit widget overrides */
.stTextArea textarea {
    background: rgba(255,255,255,0.08) !important;
    color: white !important;
    border-radius: 10px !important;
    border: 1px solid rgba(255,255,255,0.2) !important;
    font-size: 15px !important;
}
.stButton > button {
    width:100%; background:#6366f1; color:white;
    border:none; border-radius:10px;
    padding:14px; font-size:16px; font-weight:600;
}
.stButton > button:hover {
    background:#4f46e5;
    transform:translateY(-2px);
    box-shadow:0 10px 30px rgba(0,0,0,0.4);
}
label, .stTextArea label { color:white !important; font-size:15px !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Load models  (cached so they only load once)
# ─────────────────────────────────────────────
@st.cache_resource
def load_models():
    base = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base, "fake_news_model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(base, "vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_models()


# ─────────────────────────────────────────────
# Prediction logic
# ─────────────────────────────────────────────

# Linguistic signals for hybrid scoring
FAKE_SIGNALS = [
    "breaking", "shocking", "secret", "hidden", "exposed", "cover up", "cover-up",
    "they dont want", "they don't want", "big pharma", "deep state", "illuminati",
    "microchip", "miracle cure", "wake up", "share before", "gets deleted",
    "truth about", "hoax", "false flag", "rigged", "stolen", "fraudulent",
    "fake ballot", "conspiracy", "chemtrail", "mainstream media hiding",
    "scientists hate", "doctors dont want", "doctors don't want",
]

REAL_SIGNALS = [
    "according to", "study shows", "researchers found", "official statement",
    "spokesperson said", "data shows", "per cent", "percent", "published",
    "confirmed", "reuters", "associated press", "announced", "report says",
    "survey", "statistics", "government said", "court ruled", "voted", "passed",
    "peer reviewed", "peer-reviewed", "clinical trial", "press conference",
]

CATEGORY_MAP = {
    "conspiracy":  {"keywords": ["illuminati","deep state","new world order","chemtrail",
                                  "microchip","mind control","secret society","false flag"],
                    "label": "Conspiracy Theory",   "mult": 0.15},
    "health":      {"keywords": ["miracle cure","doctors don't want","big pharma","bleach cure",
                                  "vaccine causes","cures cancer","detox"],
                    "label": "Health Misinformation","mult": 0.20},
    "political":   {"keywords": ["rigged election","stolen vote","deep state plot",
                                  "government cover","election fraud"],
                    "label": "Political Misinformation","mult": 0.30},
    "financial":   {"keywords": ["guaranteed returns","get rich quick","investment secret",
                                  "crypto millionaire"],
                    "label": "Financial Scam",      "mult": 0.25},
}

EXPLANATIONS = {
    "conspiracy":  "This article contains language strongly associated with conspiracy theories and lacks verifiable sourcing.",
    "health":      "This article makes health claims that contradict established medical and scientific consensus.",
    "political":   "This article uses politically charged language typical of misinformation campaigns.",
    "financial":   "This article promotes financial claims with hallmarks of scam or misleading content.",
    "real":        "The text aligns with patterns found in credible, factual reporting.",
    "fake":        "The text exhibits linguistic patterns commonly found in fabricated or misleading news articles.",
}


def detect_category(text: str):
    t = text.lower()
    for key, data in CATEGORY_MAP.items():
        for kw in data["keywords"]:
            if kw in t:
                return key
    return None


def linguistic_credibility(text: str) -> float:
    t = text.lower()
    fake_hits = sum(1 for s in FAKE_SIGNALS if s in t)
    real_hits = sum(1 for s in REAL_SIGNALS if s in t)
    score = 50 + (real_hits * 10) - (fake_hits * 15)
    return max(5.0, min(95.0, float(score)))


def analyze(text: str) -> dict:
    text = text.strip()[:600]

    # ML model probability
    vec      = vectorizer.transform([text])
    proba    = model.predict_proba(vec)[0]   # [P(real), P(fake)]
    p_fake   = float(proba[1])               # label 1 = Fake (confirmed from notebook)
    model_cred = (1.0 - p_fake) * 100        # higher = more credible

    # Linguistic signal score
    ling_cred = linguistic_credibility(text)

    # Hybrid credibility: 40% model + 60% linguistic signals
    hybrid_cred = round(model_cred * 0.4 + ling_cred * 0.6, 1)

    # Category detection
    category_key = detect_category(text)

    # If a misinformation category is detected, apply penalty
    if category_key:
        mult        = CATEGORY_MAP[category_key]["mult"]
        hybrid_cred = round(hybrid_cred * mult, 1)
        hybrid_cred = max(2.0, hybrid_cred)
        category_label = CATEGORY_MAP[category_key]["label"]
    else:
        category_label = "Legitimate News"

    # Final verdict
    prediction = "Fake News" if hybrid_cred < 45 else "Real News"

    # Confidence: how far from the 45 boundary, scaled to 0-100
    confidence = round(min(abs(hybrid_cred - 45) * 2, 99.0), 1)
    credibility = max(1.0, min(hybrid_cred, 99.0))

    # Fact check label
    fact_check = "False" if prediction == "Fake News" else "Likely True"

    # Explanation
    if category_key and prediction == "Fake News":
        explanation = EXPLANATIONS[category_key]
    elif prediction == "Fake News":
        explanation = EXPLANATIONS["fake"]
    else:
        explanation = EXPLANATIONS["real"]

    return {
        "prediction":  prediction,
        "confidence":  confidence,
        "credibility": credibility,
        "category":    category_label,
        "fact_check":  fact_check,
        "explanation": explanation,
    }


# ─────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []


# ─────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────
st.markdown('<div class="title-text">🧠 TruthLens AI</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-text">Detect misinformation and verify credibility using AI</div>', unsafe_allow_html=True)

st.markdown('<div class="glass-card">', unsafe_allow_html=True)

news_text = st.text_area(
    "Paste news text or headline",
    height=180,
    placeholder="Paste a news article, headline, or claim here..."
)

clicked = st.button("🔍 Analyze News")

if clicked:
    if not news_text.strip():
        st.warning("Please enter some text to analyze.")
    else:
        with st.spinner("Scanning article…"):
            result = analyze(news_text)

        # Save to history
        st.session_state.history.insert(0, {
            "text":       news_text[:120],
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "category":   result["category"],
        })
        if len(st.session_state.history) > 20:
            st.session_state.history.pop()

        # ── Result label ──
        if result["prediction"] == "Fake News":
            st.markdown('<div class="result-fake">🚨 Fake News</div>', unsafe_allow_html=True)
            bar_cls = "meter-red"
        else:
            st.markdown('<div class="result-real">✅ Real News</div>', unsafe_allow_html=True)
            bar_cls = "meter-green" if result["credibility"] >= 70 else "meter-amber"

        # ── Trust bar ──
        st.markdown(f"""
        <div class="meter-wrap">
            <div class="{bar_cls}" style="width:{result['credibility']}%"></div>
        </div>
        """, unsafe_allow_html=True)

        # ── Detail box ──
        st.markdown(f"""
        <div class="detail-box">
            <b>Confidence:</b> {result['confidence']}%<br>
            <b>Trust Score:</b> {result['credibility']}/100<br>
            <b>Category:</b> {result['category']}<br>
            <b>Fact Check:</b> {result['fact_check']}<br><br>
            <b>Explanation:</b> {result['explanation']}
        </div>
        """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# History
# ─────────────────────────────────────────────
if st.session_state.history:
    st.markdown("### 🕒 Recent Checks")
    for item in st.session_state.history:
        icon = "🚨" if item["prediction"] == "Fake News" else "✅"
        st.markdown(f"""
        <div class="history-item">
            <b>{icon} {item['prediction']}</b> ({item['confidence']}%) — {item['category']}<br>
            <span style="opacity:0.7">{item['text']}…</span>
        </div>
        """, unsafe_allow_html=True)
