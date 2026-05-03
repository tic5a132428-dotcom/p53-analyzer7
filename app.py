from io import BytesIO

import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import letter

from trp53_core import *


st.set_page_config(page_title="p53 Analyzer", layout="centered")

# =========================
# ESTILO VISUAL
# =========================

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 980px;
    }

    .title-card {
        background: linear-gradient(135deg, #182848, #4b6cb7);
        padding: 30px;
        border-radius: 22px;
        color: white;
        margin-bottom: 28px;
        box-shadow: 0px 10px 30px rgba(0,0,0,0.18);
    }

    .title-card h1 {
        margin-bottom: 8px;
        font-size: 38px;
    }

    .title-card p {
        font-size: 16px;
        line-height: 1.5;
        opacity: 0.95;
    }

    .section-title {
        font-size: 24px;
        font-weight: 800;
        margin-top: 28px;
        margin-bottom: 14px;
        color: #182848;
    }

    .info-card {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 18px;
        margin-bottom: 18px;
        box-shadow: 0px 5px 18px rgba(0,0,0,0.08);
        border-left: 6px solid #4b6cb7;
    }

    .soft-card {
        background-color: #f8faff;
        padding: 18px;
        border-radius: 16px;
        margin-bottom: 14px;
        border: 1px solid #dce6ff;
    }

    .mut-badge {
        display: inline-block;
        background-color: #eaf0ff;
        color: #182848;
        padding: 7px 14px;
        border-radius: 999px;
        font-weight: 800;
        margin-top: 5px;
    }

    .source-note {
        font-size: 13px;
        color: #5f6c7b;
        line-height: 1.5;
    }

    .disclaimer-card {
        background-color: #fff4e5;
        border-left: 6px solid #ffa502;
        padding: 16px;
        border-radius: 14px;
        font-size: 14px;
        margin-bottom: 24px;
        box-shadow: 0px 4px 14px rgba(0,0,0,0.06);
    }

    .stDownloadButton button {
        background-color: #4b6cb7;
        color: white;
        border-radius: 14px;
        padding: 0.7rem 1.2rem;
        font-weight: 800;
        border: none;
    }

    .stDownloadButton button:hover {
        background-color: #182848;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# =========================
# CABEÇALHO
# =========================

st.markdown("""
<div class="title-card">
    <h1>🧬 p53 Analyzer</h1>
    <p>
        Ferramenta interativa para análise de mutações <b>TP53 / Trp53</b>,
        tradução funcional humano-rato, interpretação biológica, scoring
        e geração automática de relatório científico.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="info-card">
    <b>Como utilizar?</b><br><br>
    Introduz uma mutação proteica, por exemplo <b>R175H</b>, 
    e escolhe a espécie correspondente.
</div>

<div class="disclaimer-card">
    ⚠️ <b>Disclaimer:</b><br>
    Esta ferramenta tem finalidade académica e exploratória. 
    Não substitui validação clínica nem interpretação genética profissional.
</div>
""", unsafe_allow_html=True)


# =========================
# CARREGAR BASES
# =========================

load_databases()


# =========================
# INPUTS
# =========================

st.markdown('<div class="section-title">🔎 Introdução da mutação</div>', unsafe_allow_html=True)

species = st.radio("Espécie:", ["Humano", "Rato"])
mutation = st.text_input(
    "Mutação (ex: R175H, R172H, R248Q, R245Q)",
    "R175H"
).upper().strip()


if mutation:
    try:
        ref, pos, alt = parse_mutation(mutation)

        warning = infer_species_warning(mutation, species)
        if warning:
            st.error(warning)
            st.stop()

        if species == "Humano":
            human_pos = pos
            mouse_pos = map_position(pos, from_mouse=False)
        else:
            mouse_pos = pos
            human_pos = map_position(pos, from_mouse=True)

        aa_warning = validate_reference_amino_acid(mutation, species, human_pos)
        if aa_warning:
            st.warning(aa_warning)

        equiv = infer_equivalent_mutation(mutation, species)
        canonical = canonical_human_mutation(mutation, species)

        # =========================
        # RESUMO DA ANÁLISE
        # =========================

        st.markdown('<div class="section-title">🧭 Mapeamento e cromossomas</div>', unsafe_allow_html=True)

        st.markdown(f"""
        <div class="info-card">
            <b>Mutação analisada:</b>
            <span class="mut-badge">{mutation}</span><br><br>
            <b>Mutação humana usada para interpretação biológica:</b> {canonical}<br>
            <b>Espécie selecionada:</b> {species}
        </div>
        """, unsafe_allow_html=True)

        c_map1, c_map2 = st.columns(2)

        with c_map1:
            st.markdown(f"""
            <div class="soft-card">
                <b>Humano (TP53)</b><br><br>
                Mutação equivalente: <b>{canonical}</b><br>
                Posição: <b>{human_pos}</b><br>
                Cromossoma: <b>{CHROMOSOME_MAP['Humano']}</b>
            </div>
            """, unsafe_allow_html=True)

        with c_map2:
            st.markdown(f"""
            <div class="soft-card">
                <b>Rato (Trp53)</b><br><br>
                Mutação equivalente: <b>{equiv if species == 'Humano' else mutation}</b><br>
                Posição: <b>{mouse_pos}</b><br>
                Cromossoma: <b>{CHROMOSOME_MAP['Rato']}</b>
            </div>
            """, unsafe_allow_html=True)

        # =========================
        # CLINVAR + SCORE
        # =========================

        clinvar_data = query_clinvar(canonical)
        clinvar_text = (
            clinvar_data["clinical"]
            if clinvar_data and clinvar_data.get("clinical")
            else None
        )

        score, details = compute_score(
            mutation=mutation,
            species=species,
            human_pos=human_pos,
            clinvar=clinvar_text,
            has_equivalent=equiv is not None
        )

        st.markdown('<div class="section-title">📊 Classificação funcional</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Classificação", classify(score))

        with col2:
            st.metric("Score", f"{score}/10")

        st.markdown("""
        <div class="info-card">
            <b>Como interpretar a relevância funcional?</b><br><br>
            <b>Baixa relevância funcional:</b> pouca evidência bioinformática de impacto relevante.<br>
            <b>Relevância funcional incerta:</b> existe algum sinal, mas a evidência é limitada.<br>
            <b>Relevância funcional moderada:</b> há vários indícios de impacto biológico, mas ainda requer validação.<br>
            <b>Alta relevância funcional:</b> a mutação reúne vários critérios importantes, como localização em domínio crítico,
            hotspot, evidência curada ou conservação interespécies.<br><br>
            Esta classificação é exploratória e não corresponde a diagnóstico clínico.
        </div>
        """, unsafe_allow_html=True)

        with st.popover("ℹ️ Escala de Classificação"):
            st.write("Score exploratório, não clínico.")
            st.write("0: Baixa relevância funcional")
            st.write("1 - 2: Relevância funcional incerta")
            st.write("3 - 5: Relevância funcional moderada")
            st.write("≥ 6: Alta relevância funcional")

        with st.expander("Ver detalhes do score"):
            for d in details:
                st.write(f"• {d[0]} | {d[1]} | {d[2]}")

        # =========================
        # POTENCIAL TRANSLACIONAL
        # =========================

        translational = assess_translational_potential(
            mutation=mutation,
            species=species,
            human_pos=human_pos,
            equiv=equiv
        )

        st.markdown('<div class="section-title">🔁 Potencial translacional rato-humano</div>', unsafe_allow_html=True)

        c_trans1, c_trans2 = st.columns(2)

        with c_trans1:
            st.markdown(f"""
            <div class="soft-card">
                <b>Potencial translacional</b><br><br>
                <span style="font-size: 24px; font-weight: 800;">
                    {translational["level"]}
                </span>
            </div>
            """, unsafe_allow_html=True)

        with c_trans2:
            st.markdown(f"""
            <div class="soft-card">
                <b>Risco translacional</b><br><br>
                <span style="font-size: 24px; font-weight: 800;">
                    {translational["risk"]}
                </span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="info-card">
            <b>Score translacional:</b> {translational['score']}/10<br><br>
            <b>Interpretação:</b><br>
            {translational['interpretation']}
        </div>
        """, unsafe_allow_html=True)

        with st.expander("Ver critérios translacionais"):
            for c in translational["criteria"]:
                st.write(f"• {c[0]} | {c[1]} | {c[2]}")

        # =========================
        # MAPA PROTEICO
        # =========================

        st.markdown('<div class="section-title">🧬 Mapa da proteína p53</div>', unsafe_allow_html=True)

        fig = plot_protein_map(human_pos, mutation)
        st.pyplot(fig)
        plt.close(fig)

        # =========================
        # RESUMO DA VARIANTE
        # =========================

        db = enrich_variant(mutation, species, human_pos)

        st.markdown('<div class="section-title">📌 Resumo da variante</div>', unsafe_allow_html=True)

        st.markdown(f"""
        <div class="info-card">
            <b>Mutação analisada:</b> {mutation}<br>
            <b>Mutação humana usada para interpretação:</b> {canonical}<br>
            <b>Domínio:</b> {get_domain(human_pos)}<br>
            <b>Dados clínicos:</b> {clinvar_text if clinvar_text else 'Não disponível'}<br>
            <b>Cancros associados:</b> {', '.join(db['cancers'])}<br>
            <b>Fenótipos:</b> {', '.join(db['phenotypes'])}<br>
            <b>Contextos tumorais descritos:</b> {', '.join(db['expression'])}<br>
            <b>Frequência gnomAD:</b> {db['gnomad_freq']}<br>
            <b>Modelo de rato:</b> {db['mouse_model']}<br>
            <b>Ensaios clínicos:</b> {db['clinical_trials']}
        </div>
        """, unsafe_allow_html=True)

        with st.expander("💊 Ver estratégias terapêuticas descritas/investigadas"):
            for t in db.get("treatments", ["Não disponível"]):
                st.write(f"• {t}")

        with st.expander("📚 Ver artigo / referência principal"):
            article = db.get("article", "Não disponível")
            article_desc = db.get("article_desc", "esta mutação específica")
            st.write(f"**Artigo:** {article}")
            st.write(f"**Descrição:** {article_desc}")

        with st.expander("🗂️ Ver fontes de dados usadas"):
            st.write("• ClinVar: significância clínica, patogenicidade e fenótipos.")
            st.write("• gnomAD: frequência populacional, se ficheiro local estiver disponível.")
            st.write("• UniProt: sequência proteica e domínios funcionais.")
            st.write("• PubMed/literatura aberta: artigos, tratamentos e base curada.")
            st.write("• MGI / Alliance Genome: modelos de rato e ortologia, quando adicionados à base curada.")
            st.write("• COSMIC: não é redistribuído nem exposto na app por restrições de licenciamento.")

        # =========================
        # COMPARAÇÃO DE MÚLTIPLAS MUTAÇÕES
        # =========================

        st.markdown('<div class="section-title">📋 Comparação de múltiplas mutações</div>', unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
            Esta secção permite comparar várias mutações em simultâneo, mantendo a análise individual acima.
            A espécie é inferida automaticamente para mutações conhecidas da tabela humano-rato.
            Por exemplo: <b>R175H</b> é interpretada como humana e <b>R172H</b> como murina.
        </div>
        """, unsafe_allow_html=True)

        multi_input = st.text_area(
            "Mutações para comparar",
            "R175H, R172H, R248Q, R245Q, R273H, R270H"
        )

        if st.button("Comparar mutações"):
            comparison_df, comparison_errors = analyze_multiple_mutations(
                multi_input,
                default_species=species
            )

            if not comparison_df.empty:
                st.dataframe(comparison_df, use_container_width=True)

                csv_data = comparison_df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "📥 Descarregar tabela comparativa CSV",
                    csv_data,
                    file_name="comparacao_mutacoes_p53.csv",
                    mime="text/csv",
                )

            if comparison_errors:
                st.warning("Algumas mutações não foram analisadas:")
                for err in comparison_errors:
                    st.write(f"• {err['Mutação']}: {err['Erro']}")

        # =========================
        # RELATÓRIO PDF
        # =========================

        report = generate_report(
            mutation=mutation,
            pos=pos,
            clinvar=clinvar_text,
            score=score,
            details=details,
            species=species,
            equiv=equiv,
            human_pos=human_pos,
        )

        buffer = BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter)
        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(
            "TitleStyle",
            parent=styles["Normal"],
            fontSize=16,
            leading=20,
            spaceAfter=12,
            fontName="Helvetica-Bold",
        )

        section_style = ParagraphStyle(
            "SectionStyle",
            parent=styles["Normal"],
            fontSize=13,
            leading=16,
            spaceAfter=10,
            spaceBefore=10,
            fontName="Helvetica-Bold",
        )

        normal_style = ParagraphStyle(
            "NormalStyle",
            parent=styles["Normal"],
            fontSize=10,
            leading=14,
            spaceAfter=6,
        )

        content = []

        for line in report.split("\n"):
            clean_line = line.strip()

            if not clean_line:
                content.append(Spacer(1, 8))
            elif clean_line == "RELATÓRIO DE ANÁLISE - p53":
                content.append(Paragraph(clean_line, title_style))
            elif clean_line in [
                "MAPEAMENTO INTERESPÉCIES",
                "SCORE",
                "POTENCIAL TRANSLACIONAL RATO-HUMANO",
                "FONTES",
                "ARTIGO",
                "LIMITAÇÕES DO ESTUDO"
            ]:
                content.append(Spacer(1, 10))
                content.append(Paragraph(clean_line, section_style))
            else:
                content.append(Paragraph(clean_line, normal_style))

        fig_pdf = plot_protein_map(human_pos, mutation)
        img_buf = BytesIO()
        fig_pdf.savefig(img_buf, format="png", dpi=100, bbox_inches="tight")
        img_buf.seek(0)

        content.append(Spacer(1, 12))
        content.append(Image(img_buf, width=450, height=120))
        plt.close(fig_pdf)

        doc.build(content)
        buffer.seek(0)

        st.divider()

        st.download_button(
            "📥 Descarregar Relatório PDF Completo",
            buffer.getvalue(),
            file_name=f"Relatorio_p53_{mutation}.pdf",
            mime="application/pdf",
        )

    except ValueError:
        st.error("Formato de mutação inválido. Usa formato tipo R175H, R172H, R248Q ou R245Q.")
    except Exception as e:
        st.error(f"Erro: {e}")