import streamlit as st
from datetime import datetime

from model_training import predict_resume, get_model_metrics

from extract_text import (
    extract_text_from_docx,
    extract_text_from_pdf
)

from preprocess import preprocess_text

from skill_extraction import extract_skills

from matcher import (
    calculate_tfidf_similarity,
    calculate_bow_similarity
)

from visualization import (
    plot_skill_match,
    plot_scores_radar,
    plot_skills_bar,
    plot_confusion_matrix,
    plot_roc_curve
)



# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────

st.set_page_config(
    page_title="Resume Analyzer",
    page_icon="📄",
    layout="wide"
)



# ─────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────

if "history" not in st.session_state:
    st.session_state.history = []



# ─────────────────────────────────────────
# CSS GLOBAL
# ─────────────────────────────────────────

st.markdown(
    '''
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;600;700&display=swap');

    .stApp {
        background-color: #0F172A;
        font-family: 'Inter', sans-serif;
    }

    h1, h2, h3 {
        color: white;
    }

    .global-score-card {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
    }

    .global-score-number {
        font-family: 'Space Mono', monospace;
        font-size: 4rem;
        font-weight: 700;
        line-height: 1;
    }

    .global-score-label {
        color: #94A3B8;
        font-size: 0.9rem;
        margin-top: 0.5rem;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }

    .skill-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        margin: 3px;
        font-size: 0.8rem;
        font-weight: 600;
        font-family: 'Space Mono', monospace;
    }

    .badge-matched { background: #14532d; color: #4ade80; border: 1px solid #166534; }
    .badge-resume  { background: #1e3a5f; color: #60a5fa; border: 1px solid #1d4ed8; }
    .badge-job     { background: #3b1f6e; color: #c084fc; border: 1px solid #7c3aed; }
    .badge-missing { background: #450a0a; color: #f87171; border: 1px solid #991b1b; }

    .how-to-card {
        background: #1E293B;
        border-left: 3px solid #6366f1;
        border-radius: 8px;
        padding: 1rem 1.5rem;
        margin-bottom: 1.5rem;
        color: #CBD5E1;
        font-size: 0.9rem;
    }

    .how-to-card ol { margin: 0.5rem 0 0 1rem; padding: 0; }
    .how-to-card li { margin: 0.3rem 0; }

    .history-item {
        background: #1E293B;
        border-radius: 8px;
        padding: 0.5rem 0.75rem;
        margin: 0.4rem 0;
        font-size: 0.8rem;
        color: #CBD5E1;
        display: flex;
        justify-content: space-between;
    }

    .section-title {
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        color: #6366f1;
        margin-bottom: 0.75rem;
    }

    .metric-card {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }

    .metric-card-value {
        font-family: 'Space Mono', monospace;
        font-size: 1.8rem;
        font-weight: 700;
        color: #6366f1;
    }

    .metric-card-label {
        color: #94A3B8;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-top: 0.25rem;
    }
    </style>
    ''',
    unsafe_allow_html=True
)



# ─────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────

st.title("📄 Resume Analyzer using NLP")

st.markdown(
    "Analyze resumes and match them with job descriptions using Natural Language Processing."
)

st.markdown(
    '''
    <div class="how-to-card">
        <strong>Comment ça marche ?</strong>
        <ol>
            <li>Uploadez votre CV (.pdf ou .docx)</li>
            <li>Collez l'offre d'emploi dans le champ de droite</li>
            <li>Obtenez votre score de matching instantanément</li>
        </ol>
    </div>
    ''',
    unsafe_allow_html=True
)



# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────

st.sidebar.title("About")

st.sidebar.info(
    "Cette application extrait les compétences de votre CV "
    "et les compare avec une offre d'emploi grâce au NLP."
)

st.sidebar.divider()

sidebar_score_placeholder = st.sidebar.empty()
sidebar_badge_placeholder = st.sidebar.empty()

st.sidebar.divider()

st.sidebar.subheader("🕓 Historique")

history_placeholder = st.sidebar.empty()

def render_history():
    if not st.session_state.history:
        history_placeholder.caption("Aucune analyse pour l'instant.")
    else:
        html = ""
        for item in st.session_state.history[-5:][::-1]:
            color = (
                "#4ade80" if item["score"] >= 70
                else "#fbbf24" if item["score"] >= 40
                else "#f87171"
            )
            html += (
                f"<div class='history-item'>"
                f"<span>📄 {item['file'][:18]}…</span>"
                f"<span style='color:{color}; font-weight:700;'>{item['score']:.0f}%</span>"
                f"<span style='color:#475569;'>{item['time']}</span>"
                f"</div>"
            )
        history_placeholder.markdown(html, unsafe_allow_html=True)

render_history()



# ─────────────────────────────────────────
# MAIN LAYOUT — Upload + Job Description
# ─────────────────────────────────────────

col1, col2 = st.columns(2)

with col1:
    uploaded_file = st.file_uploader(
        "Upload Resume",
        type=["docx", "pdf"]
    )

with col2:
    job_description = st.text_area(
        "Paste Job Description",
        height=250
    )



# ─────────────────────────────────────────
# ANALYSE
# ─────────────────────────────────────────

if uploaded_file is not None and job_description:

    with st.spinner("⏳ Analyse en cours..."):

        # SAVE TEMP FILE
        try:
            if uploaded_file.name.endswith(".docx"):
                with open("temp_resume.docx", "wb") as f:
                    f.write(uploaded_file.getbuffer())
                resume_text = extract_text_from_docx("temp_resume.docx")

            elif uploaded_file.name.endswith(".pdf"):
                with open("temp_resume.pdf", "wb") as f:
                    f.write(uploaded_file.getbuffer())
                resume_text = extract_text_from_pdf("temp_resume.pdf")

            else:
                st.error("Format non supporté. Veuillez uploader un fichier .pdf ou .docx")
                st.stop()

        except Exception as e:
            st.error(f"❌ Erreur lors de la lecture du fichier : {e}")
            st.stop()

        if not resume_text or len(resume_text.strip()) < 20:
            st.warning("⚠️ Le texte extrait du CV est vide ou trop court. Vérifiez que le fichier n'est pas scanné.")
            st.stop()

        # NLP PREPROCESSING
        resume_cleaned = preprocess_text(resume_text)
        job_cleaned    = preprocess_text(job_description)

        # SKILL EXTRACTION
        resume_skills = extract_skills(resume_cleaned)
        job_skills    = extract_skills(job_cleaned)

        # SKILL MATCHING
        matched_skills = set(resume_skills).intersection(set(job_skills))
        missing_skills = set(job_skills) - set(resume_skills)

        skill_score = (
            (len(matched_skills) / len(job_skills)) * 100
            if len(job_skills) > 0 else 0
        )

        # SCORES
        tfidf_score  = calculate_tfidf_similarity(resume_cleaned, job_cleaned)
        bow_score    = calculate_bow_similarity(resume_cleaned, job_cleaned)
        global_score = skill_score * 0.5 + tfidf_score * 0.3 + bow_score * 0.2

        score_color = (
            "#4ade80" if global_score >= 70
            else "#fbbf24" if global_score >= 40
            else "#f87171"
        )

        # ML PREDICTION
        result = predict_resume(resume_cleaned)
        if isinstance(result, tuple):
            prediction, confidence = result
            conf_str = f" *(confiance : {confidence}%)*"
        else:
            prediction = int(result)
            confidence = None
            conf_str   = ""


    # ── Sidebar ──
    sidebar_score_placeholder.metric("Score Global", f"{global_score:.1f}%")
    sidebar_score_placeholder.progress(global_score / 100)

    if global_score >= 70:
        sidebar_badge_placeholder.success("✅ Bon match !")
    elif global_score >= 40:
        sidebar_badge_placeholder.warning("⚠️ Match partiel")
    else:
        sidebar_badge_placeholder.error("❌ Faible correspondance")

    st.session_state.history.append({
        "file":  uploaded_file.name,
        "score": global_score,
        "time":  datetime.now().strftime("%H:%M")
    })
    render_history()


    # ─────────────────────────────────────
    # PREDICTION ML
    # ─────────────────────────────────────

    st.divider()

    if prediction == 1:
        st.success(f"🤖 Prédiction ML : **Profil Fort** — le modèle estime que ce profil est solide.{conf_str}")
    else:
        st.error(f"🤖 Prédiction ML : **Profil Faible** — le modèle estime que ce profil est en-dessous de la médiane.{conf_str}")


    # ─────────────────────────────────────
    # SCORE GLOBAL CARD
    # ─────────────────────────────────────

    st.markdown(
        f'''
        <div class="global-score-card">
            <div class="global-score-number" style="color:{score_color};">
                {global_score:.1f}%
            </div>
            <div class="global-score-label">Score Global de Matching</div>
            <div style="color:#475569; font-size:0.78rem; margin-top:0.5rem;">
                Skills ×0.5 &nbsp;|&nbsp; TF-IDF ×0.3 &nbsp;|&nbsp; BoW ×0.2
            </div>
        </div>
        ''',
        unsafe_allow_html=True
    )


    # ─────────────────────────────────────
    # 3 MÉTRIQUES DE MATCHING
    # ─────────────────────────────────────

    st.divider()
    st.subheader("📊 Matching Results")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Skill Matching Score", f"{skill_score:.2f}%")
        st.progress(skill_score / 100)

    with c2:
        st.metric("TF-IDF Similarity", f"{tfidf_score:.2f}%")
        st.progress(tfidf_score / 100)

    with c3:
        st.metric("Bag of Words Similarity", f"{bow_score:.2f}%")
        st.progress(bow_score / 100)


    # ─────────────────────────────────────
    # SKILLS — badges colorés
    # ─────────────────────────────────────

    st.divider()

    a1, a2, a3, a4 = st.columns(4)

    with a1:
        st.markdown("<div class='section-title'>✅ Resume Skills</div>", unsafe_allow_html=True)
        if resume_skills:
            st.markdown("".join(
                f"<span class='skill-badge badge-resume'>{s}</span>"
                for s in sorted(resume_skills)
            ), unsafe_allow_html=True)
        else:
            st.caption("Aucune compétence détectée.")

    with a2:
        st.markdown("<div class='section-title'>📌 Job Skills</div>", unsafe_allow_html=True)
        if job_skills:
            st.markdown("".join(
                f"<span class='skill-badge badge-job'>{s}</span>"
                for s in sorted(job_skills)
            ), unsafe_allow_html=True)
        else:
            st.caption("Aucune compétence détectée.")

    with a3:
        st.markdown("<div class='section-title'>🎯 Matched Skills</div>", unsafe_allow_html=True)
        if matched_skills:
            st.markdown("".join(
                f"<span class='skill-badge badge-matched'>{s}</span>"
                for s in sorted(matched_skills)
            ), unsafe_allow_html=True)
        else:
            st.caption("Aucune compétence en commun.")

    with a4:
        st.markdown("<div class='section-title'>❌ Skills Manquants</div>", unsafe_allow_html=True)
        if missing_skills:
            st.markdown("".join(
                f"<span class='skill-badge badge-missing'>{s}</span>"
                for s in sorted(missing_skills)
            ), unsafe_allow_html=True)
        else:
            st.success("Toutes les compétences requises sont présentes !")


    # ─────────────────────────────────────
    # VISUALISATIONS MATCHING — 3 graphiques
    # ─────────────────────────────────────

    st.divider()
    st.subheader("📈 Visualisations du Matching")

    v1, v2, v3 = st.columns(3)

    with v1:
        st.markdown("<div class='section-title'>Skill Match (Camembert)</div>", unsafe_allow_html=True)
        st.pyplot(plot_skill_match(resume_skills, matched_skills))

    with v2:
        st.markdown("<div class='section-title'>Radar des Scores</div>", unsafe_allow_html=True)
        st.pyplot(plot_scores_radar(skill_score, tfidf_score, bow_score))

    with v3:
        st.markdown("<div class='section-title'>Comparaison Compétences</div>", unsafe_allow_html=True)
        st.pyplot(plot_skills_bar(resume_skills, job_skills, matched_skills))


    # ─────────────────────────────────────
    # MÉTRIQUES DU MODÈLE ML
    # ─────────────────────────────────────

    st.divider()
    st.subheader("🧠 Performance du Modèle ML")
    st.caption(
        f"Entraîné sur {get_model_metrics().get('n_train', '—')} exemples "
        f"· Testé sur {get_model_metrics().get('n_test', '—')} exemples"
    )

    metrics = get_model_metrics()

    m1, m2, m3, m4, m5 = st.columns(5)

    with m1:
        st.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-card-value'>{metrics.get('accuracy', 0):.1f}%</div>"
            f"<div class='metric-card-label'>Accuracy</div>"
            f"</div>",
            unsafe_allow_html=True
        )

    with m2:
        st.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-card-value'>{metrics.get('f1', 0):.1f}%</div>"
            f"<div class='metric-card-label'>F1 Score</div>"
            f"</div>",
            unsafe_allow_html=True
        )

    with m3:
        st.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-card-value'>{metrics.get('precision', 0):.1f}%</div>"
            f"<div class='metric-card-label'>Precision</div>"
            f"</div>",
            unsafe_allow_html=True
        )

    with m4:
        st.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-card-value'>{metrics.get('recall', 0):.1f}%</div>"
            f"<div class='metric-card-label'>Recall</div>"
            f"</div>",
            unsafe_allow_html=True
        )

    with m5:
        st.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-card-value'>{metrics.get('roc_auc', 0):.1f}%</div>"
            f"<div class='metric-card-label'>ROC AUC</div>"
            f"</div>",
            unsafe_allow_html=True
        )

    # Graphiques métriques ML
    st.markdown("<br>", unsafe_allow_html=True)

    g1, g2 = st.columns(2)

    with g1:
        st.markdown("<div class='section-title'>Matrice de Confusion</div>", unsafe_allow_html=True)
        if "confusion_matrix" in metrics:
            st.pyplot(plot_confusion_matrix(metrics["confusion_matrix"]))
        else:
            st.caption("Matrice non disponible — supprimez data/resume_model.joblib et relancez.")

    with g2:
        st.markdown("<div class='section-title'>Courbe ROC</div>", unsafe_allow_html=True)
        if "roc_curve" in metrics:
            st.pyplot(plot_roc_curve(
                metrics["roc_curve"]["fpr"],
                metrics["roc_curve"]["tpr"],
                metrics.get("roc_auc", 0)
            ))
        else:
            st.caption("Courbe ROC non disponible — supprimez data/resume_model.joblib et relancez.")


    # ─────────────────────────────────────
    # EXPORT RAPPORT
    # ─────────────────────────────────────

    st.divider()

    report = f"""RAPPORT D'ANALYSE DE CV
═══════════════════════════════════════
Fichier       : {uploaded_file.name}
Date          : {datetime.now().strftime("%d/%m/%Y %H:%M")}

SCORES DE MATCHING
──────────────────────────────────────
Score Global          : {global_score:.1f}%
Skill Matching Score  : {skill_score:.2f}%
TF-IDF Similarity     : {tfidf_score:.2f}%
Bag of Words          : {bow_score:.2f}%
Prédiction ML         : {"Profil Fort" if prediction == 1 else "Profil Faible"}{conf_str}

PERFORMANCE DU MODÈLE ML
──────────────────────────────────────
Accuracy              : {metrics.get('accuracy', '—')}%
F1 Score              : {metrics.get('f1', '—')}%
Precision             : {metrics.get('precision', '—')}%
Recall                : {metrics.get('recall', '—')}%
ROC AUC               : {metrics.get('roc_auc', '—')}%

COMPÉTENCES
──────────────────────────────────────
Skills du CV          : {', '.join(sorted(resume_skills)) if resume_skills else 'Aucune'}
Skills de l'offre     : {', '.join(sorted(job_skills)) if job_skills else 'Aucune'}
Skills matchés        : {', '.join(sorted(matched_skills)) if matched_skills else 'Aucun'}
Skills manquants      : {', '.join(sorted(missing_skills)) if missing_skills else 'Aucun'}
═══════════════════════════════════════
Généré par Resume Analyzer NLP
"""

    st.download_button(
        label="📥 Télécharger le rapport (.txt)",
        data=report,
        file_name=f"rapport_{uploaded_file.name.rsplit('.', 1)[0]}.txt",
        mime="text/plain"
    )
