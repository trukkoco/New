# streamlit_app.py
# UAE 12-digit HS Classifier (Streamlit)
# - Upload your HS master Excel (sheet: "HSCodeMaster")
# - Type a product description or upload a CSV (column: product_description)
# - Get top-K HS12 suggestions with confidence (%)
#
# NOTE: Confidence is a scaled similarity score (not an official probability).
#       Always confirm with Dubai Customs for binding classification.

import io
import re
import unicodedata
import numpy as np
import pandas as pd
import streamlit as st
from typing import List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import hstack

st.set_page_config(page_title="UAE 12-digit HS Classifier", layout="wide")

# ------------------------------
# Utilities
# ------------------------------
def _zero_pad(code, width):
    if pd.isna(code):
        return ""
    s = str(code).strip()
    return s.zfill(width) if s.isdigit() else s

def _norm_spaces(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def _clean(text: str) -> str:
    if not text:
        return ""
    t = str(text).lower()
    t = _norm_spaces(t)
    t = re.sub(r"[-_/.,;:(){}\[\]<>+]", " ", t)
    t = _norm_spaces(t)
    return t

def contains_all_tokens(s: str, tokens: List[str]) -> bool:
    s_low = (s or "").lower()
    return all(tok.strip().lower() in s_low for tok in tokens if tok.strip())

# ------------------------------
# Load / Index
# ------------------------------
def _prepare_master(df_raw: pd.DataFrame, use_english: bool, use_arabic: bool) -> pd.DataFrame:
    required = ["OldHSCode", "NewHSCode", "LongDescEn", "LongDescAr",
                "StatisticalQtyUnit", "DutyPercentage", "VGNMat"]
    for c in required:
        if c not in df_raw.columns:
            raise ValueError(f"Missing required column in master: {c}")

    df = df_raw.copy()
    df["OldHSCode"] = df["OldHSCode"].apply(lambda x: _zero_pad(x, 8))
    df["NewHSCode"] = df["NewHSCode"].apply(lambda x: _zero_pad(x, 12))
    df["LongDescEn"] = df["LongDescEn"].fillna("")
    df["LongDescAr"] = df["LongDescAr"].fillna("")

    # choose fields for indexing
    parts = []
    if use_english:
        parts.append(df["LongDescEn"].astype(str))
    if use_arabic:
        parts.append(df["LongDescAr"].astype(str))
    if not parts:
        parts = [df["LongDescEn"].astype(str)]  # fallback English

    df["__text__"] = _norm_spaces((" ".join(p.astype(str) for p in parts)))
    df = df[df["NewHSCode"].str.len() >= 11].reset_index(drop=True)
    return df

@st.cache_resource(show_spinner=True)
def build_index(master_bytes: bytes, sheet_name: str, use_english: bool, use_arabic: bool):
    """Cache the TF-IDF index by the content bytes + options."""
    df_raw = pd.read_excel(io.BytesIO(master_bytes), sheet_name=sheet_name)
    df = _prepare_master(df_raw, use_english=use_english, use_arabic=use_arabic)

    corpus = [_clean(x) for x in df["__text__"].tolist()]

    # Word n-grams + char n-grams for robustness
    wv = TfidfVectorizer(ngram_range=(1, 2), analyzer="word", min_df=1, max_features=200_000)
    Xw = wv.fit_transform(corpus)

    cv = TfidfVectorizer(ngram_range=(3, 5), analyzer="char", min_df=1)
    Xc = cv.fit_transform(corpus)

    X = hstack([Xw, Xc]).tocsr()
    nn = NearestNeighbors(n_neighbors=25, metric="cosine").fit(X)

    return df, wv, cv, nn

def _embed(texts: List[str], wv: TfidfVectorizer, cv: TfidfVectorizer):
    prep = [_clean(x) for x in texts]
    return hstack([wv.transform(prep), cv.transform(prep)]).tocsr()

def _scale_conf(dists: np.ndarray) -> np.ndarray:
    # Convert cosine distance -> similarity, then scale 10%..100% to 0..100
    sim = 1.0 - dists
    s = (sim - 0.10) / (1.00 - 0.10 + 1e-9)
    return np.clip(s, 0, 1) * 100.0

def classify(df: pd.DataFrame,
             wv: TfidfVectorizer,
             cv: TfidfVectorizer,
             nn: NearestNeighbors,
             query: str,
             top_k: int = 5,
             must_include: List[str] = None) -> pd.DataFrame:

    must_include = [m for m in (must_include or []) if str(m).strip()]
    Q = _embed([query], wv, cv)
    dists, idxs = nn.kneighbors(Q, n_neighbors=max(top_k, 25), return_distance=True)
    dists, idxs = dists[0], idxs[0]
    conf = _scale_conf(dists)

    rows = []
    for rank, (i, c) in enumerate(zip(idxs, conf), start=1):
        row = df.iloc[int(i)]
        desc_en = row.get("LongDescEn", "")
        desc_ar = row.get("LongDescAr", "")
        if must_include and not (contains_all_tokens(desc_en, must_include) or contains_all_tokens(desc_ar, must_include)):
            # skip candidates that don’t contain all tokens in either EN or AR descriptions
            continue
        rows.append({
            "Rank": len(rows) + 1,
            "HS12 Code": row["NewHSCode"],
            "HS8 Parent": row["OldHSCode"],
            "Description (EN)": desc_en,
            "Description (AR)": desc_ar,
            "Unit": row.get("StatisticalQtyUnit", ""),
            "Duty %": float(row.get("DutyPercentage", 0) or 0),
            "Confidence %": float(np.round(c, 2)),
            "Change Type": row.get("VGNMat", ""),
        })
        if len(rows) >= top_k:
            break

    return pd.DataFrame(rows)

# ------------------------------
# UI
# ------------------------------
st.title("UAE 12-digit HS Classifier (Streamlit)")
st.caption("Maps free-form product descriptions to **12-digit HS codes** using your master data. "
           "Confidence is a scaled similarity score — not an official probability.")

with st.sidebar:
    st.subheader("1) Master data")
    st.markdown("Upload the Excel that contains the **HSCodeMaster** sheet.")
    up = st.file_uploader("Upload HS master Excel", type=["xlsx", "xls"])
    sheet_name = st.text_input("Sheet name", value="HSCodeMaster")
    use_english = st.checkbox("Use English descriptions", value=True)
    use_arabic = st.checkbox("Use Arabic descriptions", value=True)

    st.subheader("2) Search options")
    top_k = st.slider("Top K results", min_value=1, max_value=15, value=5)
    must_include_str = st.text_input("Must include tokens (comma-separated)", value="")
    must_include = [t.strip() for t in must_include_str.split(",") if t.strip()]

    st.subheader("3) Bulk classification")
    bulk_csv = st.file_uploader("Upload CSV (col: product_description)", type=["csv"])

# Load master bytes (from upload or stop)
if up is None:
    st.warning("⬆️ Please upload your HS master Excel to build the index.")
    st.stop()

try:
    master_bytes = up.read()
    df_master, wv, cv, nn = build_index(master_bytes, sheet_name, use_english, use_arabic)
    st.success(f"Loaded master: {len(df_master):,} lines.")
except Exception as e:
    st.error(f"Failed to load/index master: {e}")
    st.stop()

# Single query
st.markdown("### Single query")
col_q1, col_q2 = st.columns([3, 1])
with col_q1:
    query = st.text_input("Enter a product description",
                          value="night vision binoculars",
                          placeholder="e.g., lithium-ion battery for mobile phones, 4000mAh")
with col_q2:
    run_btn = st.button("Classify", type="primary", use_container_width=True)

if run_btn and query.strip():
    out = classify(df_master, wv, cv, nn, query.strip(), top_k=top_k, must_include=must_include)
    if out.empty:
        st.warning("No candidates matched your token filter. Try clearing ‘must include’ or adjusting the query.")
    else:
        st.dataframe(out, use_container_width=True, hide_index=True)
        st.download_button("Download results (CSV)",
                           data=out.to_csv(index=False),
                           file_name="hs_results_single.csv",
                           mime="text/csv")

st.markdown("---")

# Bulk mode
st.markdown("### Bulk classification (CSV)")
if bulk_csv is not None:
    try:
        df_products = pd.read_csv(bulk_csv)
        if "product_description" not in df_products.columns:
            st.error("CSV must contain a column named `product_description`.")
        else:
            prog = st.empty()
            results = []
            for i, desc in enumerate(df_products["product_description"].astype(str).fillna("").tolist(), start=1):
                if not desc.strip():
                    continue
                out = classify(df_master, wv, cv, nn, desc.strip(), top_k=top_k, must_include=must_include)
                if out.empty:
                    # keep a placeholder row so the user sees the unmatched record
                    results.append({
                        "Input": desc, "Rank": "", "HS12 Code": "", "HS8 Parent": "",
                        "Description (EN)": "", "Description (AR)": "", "Unit": "",
                        "Duty %": "", "Confidence %": "", "Change Type": ""
                    })
                else:
                    for _, row in out.iterrows():
                        rec = {"Input": desc}
                        rec.update(row.to_dict())
                        results.append(rec)
                if i % 25 == 0:
                    prog.info(f"Processed {i}/{len(df_products)} rows…")
            prog.empty()
            df_out = pd.DataFrame(results)
            st.success(f"Done. Classified {len(df_products)} inputs.")
            st.dataframe(df_out, use_container_width=True, hide_index=True)
            st.download_button("Download all results (CSV)",
                               data=df_out.to_csv(index=False),
                               file_name="hs_results_bulk.csv",
                               mime="text/csv")
    except Exception as e:
        st.error(f"Bulk classification failed: {e}")

# Footer note
st.markdown(
    "> **Disclaimer**: This tool provides best-effort suggestions. For binding classification, "
    "refer to official Dubai Customs guidance (e.g., Al Munasiq / reclassification services)."
)
