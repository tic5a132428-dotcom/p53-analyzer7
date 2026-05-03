import os
import re
import matplotlib
matplotlib.use("Agg")

import requests
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from Bio.Align import PairwiseAligner


DATA_DIR = "data"
CURATED_PATH = os.path.join(DATA_DIR, "curated_tp53.csv")
CLINVAR_PATH = os.path.join(DATA_DIR, "clinvar.tsv")
GNOMAD_PATH = os.path.join(DATA_DIR, "gnomad_tp53.csv")


CHROMOSOME_MAP = {
    "Humano": "17p13.1",
    "Rato": "11B2"
}


DOMINIOS = [
    {"nome": "TAD", "inicio": 1, "fim": 42, "cor": "#FF9999"},
    {"nome": "PRD", "inicio": 63, "fim": 94, "cor": "#99FF99"},
    {"nome": "DBD", "inicio": 95, "fim": 289, "cor": "#9999FF"},
    {"nome": "OD", "inicio": 323, "fim": 355, "cor": "#FFFF99"},
    {"nome": "CTD", "inicio": 356, "fim": 393, "cor": "#FFCC99"},
]


HUMAN_TO_MOUSE = {
    "R175H": "R172H",
    "Y220C": "Y217C",
    "G245S": "G242S",
    "R248Q": "R245Q",
    "R248W": "R245W",
    "R249S": "R246S",
    "R273H": "R270H",
    "R273C": "R270C",
    "R282W": "R279W",
    "V157F": "V154F",
    "R158L": "R155L",
    "R196*": "R193*",
    "R213*": "R210*",
    "C238Y": "C235Y",
    "C242F": "C239F",
    "R337H": "R334H",
}

MOUSE_TO_HUMAN = {v: k for k, v in HUMAN_TO_MOUSE.items()}


HOTSPOT_POSITIONS_HUMAN = {
    157, 158, 175, 196, 213, 220, 238, 242,
    245, 248, 249, 273, 282, 337
}


AA3 = {
    "A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys",
    "Q": "Gln", "E": "Glu", "G": "Gly", "H": "His", "I": "Ile",
    "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe", "P": "Pro",
    "S": "Ser", "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val",
    "*": "Ter"
}


DEFAULT_CURATED_DATA = {
    "R175H": {
        "cancers": ["Mama", "Pulmão", "Ovário", "Cólon"],
        "phenotypes": ["Neoplasia", "Proliferação celular", "Perda de função", "Possível ganho de função"],
        "expression": ["Mama", "Pulmão", "Ovário", "Cólon"],
        "gnomad_freq": "Não disponível localmente; requer ficheiro gnomAD atualizado",
        "mouse_model": "Modelo murino equivalente Trp53 R172H; tumores espontâneos e modelos pré-clínicos",
        "clinical_trials": "Ensaios e investigação com reativadores de p53 mutante",
        "treatments": ["APR-246/Eprenetapopt em investigação", "Reativação de p53 mutante", "Terapias combinatórias experimentais"],
        "article": "https://pubmed.ncbi.nlm.nih.gov/29670092/",
        "article_desc": "reativação farmacológica de p53 mutante, incluindo modelos com R175H"
    },
    "Y220C": {
        "cancers": ["Pulmão", "Cólon", "Leucemia", "Tumores sólidos"],
        "phenotypes": ["Instabilidade estrutural", "Criação de cavidade farmacologicamente explorável", "Perda parcial de função"],
        "expression": ["Pulmão", "Cólon", "Tecido hematológico"],
        "gnomad_freq": "Não disponível localmente; requer ficheiro gnomAD atualizado",
        "mouse_model": "Modelos pré-clínicos para estabilização seletiva de p53 Y220C",
        "clinical_trials": "Ensaios/investigação com estabilizadores seletivos de p53 Y220C",
        "treatments": ["Rezatapopt/PC14586 em investigação", "Estabilizadores de p53 Y220C", "Moléculas restauradoras de conformação"],
        "article": "https://pubmed.ncbi.nlm.nih.gov/36197521/",
        "article_desc": "moléculas específicas para p53 Y220C e restauração da estabilidade/conformação da proteína"
    },
    "G245S": {
        "cancers": ["Mama", "Cólon", "Pulmão", "Tumores sólidos"],
        "phenotypes": ["Alteração do domínio de ligação ao ADN", "Perda de função", "Hotspot estrutural"],
        "expression": ["Mama", "Cólon", "Pulmão"],
        "gnomad_freq": "Não disponível localmente; requer ficheiro gnomAD atualizado",
        "mouse_model": "Modelos celulares e murinos usados em estudos funcionais de p53 mutante",
        "clinical_trials": "Investigação pré-clínica em reativação de p53",
        "treatments": ["Terapias experimentais de reativação p53", "Estratégias pró-ferroptose em investigação"],
        "article": "https://pubmed.ncbi.nlm.nih.gov/20407015/",
        "article_desc": "impacto funcional de mutações no domínio de ligação ao ADN da p53"
    },
    "R248Q": {
        "cancers": ["Cólon", "Pulmão", "Mama", "Ovário", "Tumores sólidos"],
        "phenotypes": ["Hotspot de contacto com ADN", "Perda de ligação ao ADN", "Perda de função", "Possível ganho de função"],
        "expression": ["Cólon", "Pulmão", "Mama", "Ovário"],
        "gnomad_freq": "Não disponível localmente; requer ficheiro gnomAD atualizado",
        "mouse_model": "Equivalente murino aproximado Trp53 R245Q; modelos celulares e murinos de p53 mutante",
        "clinical_trials": "Investigação em reativação de p53 e vulnerabilidades de p53 mutante",
        "treatments": ["Reativadores de p53 em investigação", "Estratégias pró-ferroptose", "Terapias combinatórias experimentais"],
        "article": "https://civicdb.org/variants/123/summary",
        "article_desc": "hotspot clássico de contacto com ADN no domínio DBD da p53"
    },
    "R248W": {
        "cancers": ["Cólon", "Pulmão", "Mama", "Tumores sólidos"],
        "phenotypes": ["Hotspot de contacto com ADN", "Perda de ligação ao ADN", "Perda de função"],
        "expression": ["Cólon", "Pulmão", "Mama"],
        "gnomad_freq": "Não disponível localmente; requer ficheiro gnomAD atualizado",
        "mouse_model": "Equivalente murino aproximado Trp53 R245W; modelos celulares e murinos usados em estudos de p53 mutante",
        "clinical_trials": "Investigação pré-clínica e translacional",
        "treatments": ["Reativadores de p53 em investigação", "Terapias combinatórias experimentais"],
        "article": "https://civicdb.org/variants/124/summary",
        "article_desc": "hotspot clássico de contacto com ADN associado a perda de função"
    },
    "R249S": {
        "cancers": ["Fígado", "Cólon", "Pulmão", "Tumores sólidos"],
        "phenotypes": ["Hotspot TP53", "Perda de função", "Associação a carcinoma hepatocelular em contextos de exposição a aflatoxina"],
        "expression": ["Fígado", "Cólon", "Pulmão"],
        "gnomad_freq": "Não disponível localmente; requer ficheiro gnomAD atualizado",
        "mouse_model": "Equivalente murino aproximado Trp53 R246S; modelos celulares e murinos usados para estudo de mutações hotspot",
        "clinical_trials": "Investigação pré-clínica",
        "treatments": ["Reativadores de p53 em investigação", "Estratégias pró-ferroptose experimentais"],
        "article": "https://pubmed.ncbi.nlm.nih.gov/19366907/",
        "article_desc": "associação entre TP53 R249S, exposição a aflatoxina e carcinoma hepatocelular"
    },
    "R273H": {
        "cancers": ["Cólon", "Pulmão", "Mama", "Ovário", "Tumores sólidos"],
        "phenotypes": ["Hotspot de contacto com ADN", "Perda de ligação ao ADN", "Perda de função", "Possível ganho de função"],
        "expression": ["Cólon", "Pulmão", "Mama", "Ovário"],
        "gnomad_freq": "Não disponível localmente; requer ficheiro gnomAD atualizado",
        "mouse_model": "Equivalente murino aproximado Trp53 R270H; modelos celulares e murinos de TP53 mutante",
        "clinical_trials": "Investigação em vulnerabilidades de p53 mutante",
        "treatments": ["Reativadores de p53 em investigação", "Estratégias pró-ferroptose", "Terapias combinatórias experimentais"],
        "article": "https://civicdb.org/variants/122/summary",
        "article_desc": "hotspot de contacto com ADN TP53 R273H e interpretações clínicas curadas"
    },
    "R273C": {
        "cancers": ["Cólon", "Pulmão", "Mama", "Tumores sólidos"],
        "phenotypes": ["Hotspot de contacto com ADN", "Alteração da ligação ao ADN", "Perda de função"],
        "expression": ["Cólon", "Pulmão", "Mama"],
        "gnomad_freq": "Não disponível localmente; requer ficheiro gnomAD atualizado",
        "mouse_model": "Equivalente murino aproximado Trp53 R270C; modelos celulares e murinos de TP53 mutante",
        "clinical_trials": "Investigação pré-clínica",
        "treatments": ["Reativadores de p53 em investigação", "Terapias combinatórias experimentais"],
        "article": "https://civicdb.org/variants/125/summary",
        "article_desc": "hotspot de contacto com ADN no domínio DBD da p53"
    },
    "R282W": {
        "cancers": ["Mama", "Pulmão", "Cólon", "Tumores sólidos"],
        "phenotypes": ["Hotspot estrutural", "Destabilização do domínio DBD", "Perda de função"],
        "expression": ["Mama", "Pulmão", "Cólon"],
        "gnomad_freq": "Não disponível localmente; requer ficheiro gnomAD atualizado",
        "mouse_model": "Equivalente murino aproximado Trp53 R279W; modelos celulares e murinos usados para estudo funcional de p53 mutante",
        "clinical_trials": "Investigação pré-clínica",
        "treatments": ["Reativadores de p53 em investigação", "Terapias combinatórias experimentais"],
        "article": "https://civicdb.org/variants/127/summary",
        "article_desc": "hotspot estrutural no domínio de ligação ao ADN da p53"
    },
    "V157F": {
        "cancers": ["Pulmão", "Cólon", "Tumores sólidos"],
        "phenotypes": ["Mutação no domínio DBD", "Alteração estrutural", "Possível perda de função"],
        "expression": ["Pulmão", "Cólon"],
        "gnomad_freq": "Não disponível localmente; requer ficheiro gnomAD atualizado",
        "mouse_model": "Equivalente murino aproximado Trp53 V154F; modelos celulares usados em estudos funcionais de p53 mutante",
        "clinical_trials": "Investigação pré-clínica",
        "treatments": ["Reativadores de p53 em investigação"],
        "article": "https://civicdb.org/variants/126/summary",
        "article_desc": "mutação no domínio de ligação ao ADN associada a alteração funcional"
    },
    "R158L": {
        "cancers": ["Pulmão", "Cólon", "Tumores sólidos"],
        "phenotypes": ["Mutação no domínio DBD", "Impacto funcional provável"],
        "expression": ["Pulmão", "Cólon"],
        "gnomad_freq": "Não disponível localmente; requer ficheiro gnomAD atualizado",
        "mouse_model": "Equivalente murino aproximado Trp53 R155L; modelos funcionais podem ser necessários para validação",
        "clinical_trials": "Investigação pré-clínica limitada",
        "treatments": ["Sem tratamento específico aprovado; considerar contexto molecular global"],
        "article": "https://www.ncbi.nlm.nih.gov/clinvar/",
        "article_desc": "interpretação clínica de variantes TP53 em bases de dados públicas como ClinVar"
    },
    "R196*": {
        "cancers": ["Tumores sólidos"],
        "phenotypes": ["Mutação nonsense", "Perda de função", "Truncação proteica"],
        "expression": ["Variável"],
        "gnomad_freq": "Não disponível localmente; requer ficheiro gnomAD atualizado",
        "mouse_model": "Equivalente murino aproximado Trp53 R193*; modelos de perda de função Trp53 relevantes",
        "clinical_trials": "Investigação pré-clínica limitada",
        "treatments": ["Sem tratamento específico aprovado; possível relevância de estratégias para mutações truncantes"],
        "article": "https://pubmed.ncbi.nlm.nih.gov/8910896/",
        "article_desc": "mutações nonsense em TP53 e consequências funcionais de truncação proteica"
    },
    "R213*": {
        "cancers": ["Tumores sólidos"],
        "phenotypes": ["Mutação nonsense", "Perda de função", "Truncação proteica"],
        "expression": ["Variável"],
        "gnomad_freq": "Não disponível localmente; requer ficheiro gnomAD atualizado",
        "mouse_model": "Equivalente murino aproximado Trp53 R210*; modelos de perda de função Trp53 relevantes",
        "clinical_trials": "Investigação em terapias de readthrough para mutações nonsense",
        "treatments": ["Estratégias de readthrough em investigação", "Abordagem dependente do tumor"],
        "article": "https://pubmed.ncbi.nlm.nih.gov/20197481/",
        "article_desc": "estratégias de readthrough farmacológico em mutações nonsense incluindo TP53"
    },
    "C238Y": {
        "cancers": ["Cólon", "Pulmão", "Mama", "Tumores sólidos"],
        "phenotypes": ["Mutação no domínio DBD", "Possível alteração estrutural", "Perda de função provável"],
        "expression": ["Cólon", "Pulmão", "Mama"],
        "gnomad_freq": "Não disponível localmente; requer ficheiro gnomAD atualizado",
        "mouse_model": "Equivalente murino aproximado Trp53 C235Y; modelos funcionais podem ser necessários para validação",
        "clinical_trials": "Investigação pré-clínica",
        "treatments": ["Sem tratamento específico aprovado; considerar contexto molecular global"],
        "article": "https://www.ncbi.nlm.nih.gov/clinvar/",
        "article_desc": "interpretação clínica de variantes TP53 no domínio de ligação ao ADN"
    },
    "C242F": {
        "cancers": ["Tumores sólidos"],
        "phenotypes": ["Mutação no domínio DBD", "Possível alteração estrutural"],
        "expression": ["Variável"],
        "gnomad_freq": "Não disponível localmente; requer ficheiro gnomAD atualizado",
        "mouse_model": "Equivalente murino aproximado Trp53 C239F; modelos funcionais podem ser necessários para validação",
        "clinical_trials": "Investigação pré-clínica limitada",
        "treatments": ["Sem tratamento específico aprovado; considerar contexto molecular global"],
        "article": "https://www.ncbi.nlm.nih.gov/clinvar/",
        "article_desc": "interpretação clínica de variantes TP53 raras no domínio de ligação ao ADN"
    },
    "R337H": {
        "cancers": ["Tumores adrenocorticais", "Tumores pediátricos", "Predisposição hereditária"],
        "phenotypes": ["Alteração no domínio de oligomerização", "Predisposição tumoral em alguns contextos", "Penetrância variável"],
        "expression": ["Variável"],
        "gnomad_freq": "Não disponível localmente; requer ficheiro gnomAD atualizado",
        "mouse_model": "Equivalente murino aproximado Trp53 R334H; modelos de predisposição tumoral Trp53 relevantes",
        "clinical_trials": "Aconselhamento genético e vigilância em contexto hereditário",
        "treatments": ["Vigilância clínica", "Abordagem dependente do tumor"],
        "article": "https://pubmed.ncbi.nlm.nih.gov/31744167/",
        "article_desc": "associação de TP53 R337H com predisposição para tumores adrenocorticais pediátricos"
    },
}


CURATED_DF = None
CLINVAR_DF = None
GNOMAD_DF = None


def _is_missing(value):
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except Exception:
        pass
    value = str(value).strip()
    if not value:
        return True
    return value.lower() in ["nan", "n/a", "na", "none", "não disponível"]


def _safe_text(value, fallback="Não disponível"):
    if _is_missing(value):
        return fallback
    return str(value).strip()


def _safe_split(value, fallback=None):
    if fallback is None:
        fallback = ["Não disponível"]
    if _is_missing(value):
        return fallback
    value = str(value).strip()
    parts = [x.strip() for x in value.split(";") if x.strip()]
    return parts if parts else fallback


def load_databases():
    load_curated()
    load_clinvar()
    load_gnomad()


def load_curated():
    global CURATED_DF
    if CURATED_DF is not None:
        return
    if os.path.exists(CURATED_PATH):
        try:
            CURATED_DF = pd.read_csv(CURATED_PATH)
        except Exception:
            CURATED_DF = None


def load_clinvar():
    global CLINVAR_DF
    if CLINVAR_DF is not None:
        return
    if os.path.exists(CLINVAR_PATH):
        try:
            CLINVAR_DF = pd.read_csv(CLINVAR_PATH, sep="\t", low_memory=False)
        except Exception:
            CLINVAR_DF = None


def load_gnomad():
    global GNOMAD_DF
    if GNOMAD_DF is not None:
        return
    if os.path.exists(GNOMAD_PATH):
        try:
            GNOMAD_DF = pd.read_csv(GNOMAD_PATH)
        except Exception:
            GNOMAD_DF = None


def parse_mutation(mutation):
    mutation = mutation.strip().upper()
    match = re.fullmatch(r"([A-Z])(\d+)([A-Z*])", mutation)
    if not match:
        raise ValueError("Formato inválido. Use, por exemplo, R175H.")
    ref = match.group(1)
    pos = int(match.group(2))
    alt = match.group(3)
    return ref, pos, alt


def mutation_to_long(mutation):
    ref, pos, alt = parse_mutation(mutation)
    return f"{AA3.get(ref, ref)}{pos}{AA3.get(alt, alt)}"


def mutation_to_p_hgvs(mutation):
    return f"p.{mutation_to_long(mutation)}"


def get_seq(uid):
    try:
        r = requests.get(
            f"https://rest.uniprot.org/uniprotkb/{uid}.fasta",
            timeout=5
        )
        if r.status_code == 200:
            return "".join(r.text.split("\n")[1:])
    except Exception:
        pass
    return None


mouse_seq = get_seq("P02340")
human_seq = get_seq("P04637")

aligner = PairwiseAligner(mode="global")
alignment = aligner.align(mouse_seq, human_seq)[0] if mouse_seq and human_seq else None


def validate_reference_amino_acid(mutation, species, human_pos):
    ref, pos, alt = parse_mutation(mutation)

    if human_seq is None:
        return None

    if human_pos < 1 or human_pos > len(human_seq):
        return "Atenção: a posição calculada está fora do comprimento esperado da proteína humana p53."

    expected_ref = human_seq[human_pos - 1]

    if species == "Humano" and ref != expected_ref:
        return f"Atenção: na posição humana {human_pos}, o aminoácido esperado é {expected_ref}, não {ref}."

    return None


def map_position(pos, from_mouse=True):
    if alignment is None:
        if from_mouse:
            return pos + 3
        return max(1, pos - 3)

    m_idx, h_idx = (0, 1) if from_mouse else (1, 0)
    blocks = alignment.aligned
    c1 = c2 = 0

    for b1, b2 in zip(blocks[m_idx], blocks[h_idx]):
        for _ in range(b1[1] - b1[0]):
            c1 += 1
            c2 += 1
            if c1 == pos:
                return c2

    if from_mouse:
        return pos + 3
    return max(1, pos - 3)


def get_domain(pos):
    for d in DOMINIOS:
        if d["inicio"] <= pos <= d["fim"]:
            return d["nome"]
    return "Linker"


def infer_species_warning(mutation, selected_species):
    if selected_species == "Humano" and mutation in MOUSE_TO_HUMAN:
        return "Mutação de rato detetada em contexto humano. Tente selecionar Rato."
    if selected_species == "Rato" and mutation in HUMAN_TO_MOUSE:
        return "Mutação humana detetada em contexto de rato. Tente selecionar Humano."
    return None


def infer_equivalent_mutation(mutation, species):
    ref, pos, alt = parse_mutation(mutation)

    if species == "Humano":
        if mutation in HUMAN_TO_MOUSE:
            return HUMAN_TO_MOUSE[mutation]
        mouse_pos = map_position(pos, from_mouse=False)
        return f"{ref}{mouse_pos}{alt}"

    if mutation in MOUSE_TO_HUMAN:
        return MOUSE_TO_HUMAN[mutation]

    human_pos = map_position(pos, from_mouse=True)
    return f"{ref}{human_pos}{alt}"


def canonical_human_mutation(mutation, species):
    if species == "Humano":
        return mutation
    return MOUSE_TO_HUMAN.get(mutation, infer_equivalent_mutation(mutation, "Rato"))


def infer_species_from_mutation(mutation, default_species="Humano"):
    mutation = mutation.upper().strip()

    if mutation in HUMAN_TO_MOUSE:
        return "Humano"

    if mutation in MOUSE_TO_HUMAN:
        return "Rato"

    return default_species


def query_curated(mutation):
    load_curated()

    mutation = mutation.upper()
    fallback = DEFAULT_CURATED_DATA.get(mutation)

    if CURATED_DF is not None:
        try:
            res = CURATED_DF[
                CURATED_DF["mutation"].astype(str).str.upper() == mutation
            ]

            if not res.empty:
                row = res.iloc[0]
                return {
                    "cancers": _safe_split(row.get("cancers"), fallback.get("cancers") if fallback else ["Não disponível"]),
                    "phenotypes": _safe_split(row.get("phenotypes"), fallback.get("phenotypes") if fallback else ["Não disponível"]),
                    "expression": _safe_split(row.get("expression"), fallback.get("expression") if fallback else ["Não disponível"]),
                    "gnomad_freq": _safe_text(row.get("gnomad_freq"), fallback.get("gnomad_freq") if fallback else "Não disponível localmente; requer ficheiro gnomAD atualizado"),
                    "mouse_model": _safe_text(row.get("mouse_model"), fallback.get("mouse_model") if fallback else "Não disponível"),
                    "clinical_trials": _safe_text(row.get("clinical_trials"), fallback.get("clinical_trials") if fallback else "Não disponível"),
                    "treatments": _safe_split(row.get("treatments"), fallback.get("treatments") if fallback else ["Não disponível"]),
                    "article": _safe_text(row.get("article"), fallback.get("article") if fallback else "Não disponível"),
                    "article_desc": _safe_text(row.get("article_desc"), fallback.get("article_desc") if fallback else "esta mutação específica"),
                }
        except Exception:
            pass

    return fallback


def query_clinvar(mutation):
    load_clinvar()

    if CLINVAR_DF is None:
        return None

    try:
        df = CLINVAR_DF.copy()

        if "GeneSymbol" in df.columns:
            df = df[df["GeneSymbol"].astype(str).str.upper() == "TP53"]

        short_name = mutation.upper()
        long_name = mutation_to_long(mutation)
        hgvs_name = mutation_to_p_hgvs(mutation)

        search_cols = [
            col for col in [
                "Name", "Protein change", "HGVS_c", "HGVS_p",
                "VariationID", "PhenotypeList"
            ]
            if col in df.columns
        ]

        if not search_cols:
            return None

        mask = pd.Series(False, index=df.index)

        for col in search_cols:
            values = df[col].astype(str)
            mask = mask | values.str.contains(short_name, case=False, na=False)
            mask = mask | values.str.contains(long_name, case=False, na=False)
            mask = mask | values.str.contains(hgvs_name, case=False, na=False)

        res = df[mask]

        if res.empty:
            return None

        row = res.iloc[0]

        clinical = None
        phenotype = None
        review_status = None

        for col in [
            "ClinicalSignificance",
            "GermlineClassification",
            "SomaticClinicalImpact",
            "Oncogenicity"
        ]:
            if col in row and not pd.isna(row.get(col)):
                clinical = str(row.get(col))
                break

        if "PhenotypeList" in row and not pd.isna(row.get("PhenotypeList")):
            phenotype = str(row.get("PhenotypeList"))

        if "ReviewStatus" in row and not pd.isna(row.get("ReviewStatus")):
            review_status = str(row.get("ReviewStatus"))

        return {
            "clinical": clinical,
            "phenotype": phenotype,
            "review_status": review_status
        }

    except Exception:
        return None


def query_gnomad(mutation):
    load_gnomad()

    if GNOMAD_DF is None:
        return None

    try:
        candidates = ["mutation", "protein_change", "Protein_change", "aa_change"]

        col = None
        for c in candidates:
            if c in GNOMAD_DF.columns:
                col = c
                break

        if col is None:
            return None

        res = GNOMAD_DF[
            GNOMAD_DF[col].astype(str).str.upper() == mutation.upper()
        ]

        if res.empty:
            return None

        row = res.iloc[0]

        for freq_col in ["frequency", "af", "AF", "allele_frequency"]:
            if freq_col in row and not pd.isna(row.get(freq_col)):
                return str(row.get(freq_col))

    except Exception:
        return None

    return None


def enrich_variant(mutation, species, human_pos):
    canonical = canonical_human_mutation(mutation, species)

    curated = query_curated(canonical)

    if curated:
        gnomad_freq = query_gnomad(canonical)
        if gnomad_freq:
            curated["gnomad_freq"] = gnomad_freq
        elif _is_missing(curated.get("gnomad_freq")):
            curated["gnomad_freq"] = "Não disponível localmente; requer ficheiro gnomAD atualizado"
        return curated

    clinvar_data = query_clinvar(canonical)
    gnomad_freq = query_gnomad(canonical)

    cancers = ["Não disponível"]
    phenotypes = ["Não disponível"]

    if clinvar_data:
        if clinvar_data.get("phenotype"):
            cancers = [clinvar_data["phenotype"]]
        if clinvar_data.get("clinical"):
            phenotypes = [clinvar_data["clinical"]]

    if phenotypes == ["Não disponível"] and get_domain(human_pos) == "DBD":
        phenotypes = ["Possível impacto funcional por localização no domínio de ligação ao ADN"]

    return {
        "cancers": cancers,
        "phenotypes": phenotypes,
        "expression": ["Não disponível"],
        "gnomad_freq": gnomad_freq if gnomad_freq else "Não disponível localmente; requer ficheiro gnomAD atualizado",
        "mouse_model": "Não disponível",
        "clinical_trials": "Não disponível",
        "treatments": ["Não disponível"],
        "article": "Não disponível",
        "article_desc": "esta mutação específica",
    }


def compute_score(mutation, species, human_pos, clinvar, has_equivalent):
    canonical = canonical_human_mutation(mutation, species)

    score = 0
    details = []

    if 95 <= human_pos <= 289:
        score += 2
        details.append(("Domínio DBD", "+2", "Região crítica (máx: +2)"))

    if query_curated(canonical):
        score += 3
        details.append(("Mutação conhecida", "+3", "Evidência curada (máx: +3)"))

    if human_pos in HOTSPOT_POSITIONS_HUMAN:
        score += 3
        details.append(("Hotspot", "+3", "Alta recorrência funcional (máx: +3)"))

    if has_equivalent:
        score += 2
        details.append(("Equivalente interespécies", "+2", "Conservação funcional (máx: +2)"))

    return min(score, 10), details


def classify(score):
    if score >= 6:
        return "Alta relevância funcional"
    if score >= 3:
        return "Relevância funcional moderada"
    if score >= 1:
        return "Relevância funcional incerta"
    return "Baixa relevância funcional"


def assess_translational_potential(mutation, species, human_pos, equiv):
    canonical = canonical_human_mutation(mutation, species)
    curated = query_curated(canonical)
    domain = get_domain(human_pos)

    criteria = []
    score = 0

    if equiv:
        score += 2
        criteria.append(("Equivalência da mutação", "Forte", "Existe uma mutação equivalente ou aproximada entre Trp53 murino e TP53 humano."))
    else:
        criteria.append(("Equivalência da mutação", "Limitada", "Não foi identificada uma equivalência direta para a mutação."))

    if domain != "Linker":
        score += 2
        criteria.append(("Conservação do domínio funcional", "Forte", f"A mutação localiza-se no domínio {domain}, permitindo comparação funcional mais plausível."))
    else:
        criteria.append(("Conservação do domínio funcional", "Limitada", "A mutação localiza-se numa região linker, onde a interpretação funcional é menos direta."))

    if human_pos in HOTSPOT_POSITIONS_HUMAN:
        score += 2
        criteria.append(("Hotspot humano conhecido", "Forte", "A posição corresponde a um hotspot recorrente em TP53 humano."))
    else:
        criteria.append(("Hotspot humano conhecido", "Limitada/Moderada", "A posição não está na lista principal de hotspots usada pela aplicação."))

    if curated:
        score += 2
        criteria.append(("Evidência humana disponível", "Moderada/Forte", "Existe informação curada associada à mutação humana equivalente."))
    else:
        criteria.append(("Evidência humana disponível", "Limitada", "Não existe informação curada local para esta mutação."))

    mouse_model_text = curated.get("mouse_model") if curated else None
    if mouse_model_text and not _is_missing(mouse_model_text):
        score += 2
        criteria.append(("Modelo murino ou pré-clínico descrito", "Moderada/Forte", "Existe referência a modelo murino, celular ou pré-clínico relevante."))
    else:
        criteria.append(("Modelo murino ou pré-clínico descrito", "Limitada", "Não existe modelo murino específico descrito na base curada local."))

    if score >= 8:
        level = "Potencial translacional elevado"
        risk = "Risco translacional moderado"
    elif score >= 5:
        level = "Potencial translacional intermédio"
        risk = "Risco translacional moderado/alto"
    else:
        level = "Potencial translacional limitado"
        risk = "Risco translacional alto"

    interpretation = (
        "Esta avaliação estima o racional biológico para translação rato-humano. "
        "Não prevê eficácia clínica em humanos. Para desenho de ensaio clínico, seriam ainda necessários "
        "dados de dose, toxicidade, farmacocinética, farmacodinâmica, tipo tumoral, co-mutações, "
        "microambiente tumoral e validação experimental adicional."
    )

    return {
        "score": score,
        "level": level,
        "risk": risk,
        "criteria": criteria,
        "interpretation": interpretation
    }


def analyze_variant_summary(mutation, species=None):
    mutation = mutation.upper().strip()

    if species is None:
        species = infer_species_from_mutation(mutation)

    ref, pos, alt = parse_mutation(mutation)

    if species == "Humano":
        human_pos = pos
        mouse_pos = map_position(pos, from_mouse=False)
    else:
        mouse_pos = pos
        human_pos = map_position(pos, from_mouse=True)

    equiv = infer_equivalent_mutation(mutation, species)
    canonical = canonical_human_mutation(mutation, species)

    clinvar_data = query_clinvar(canonical)
    clinvar_text = (
        clinvar_data["clinical"]
        if clinvar_data and clinvar_data.get("clinical")
        else None
    )

    score, details = compute_score(
        mutation,
        species,
        human_pos,
        clinvar_text,
        equiv is not None
    )

    translational = assess_translational_potential(
        mutation,
        species,
        human_pos,
        equiv
    )

    db = enrich_variant(mutation, species, human_pos)

    return {
        "Mutação analisada": mutation,
        "Espécie inferida": species,
        "Mutação humana": canonical,
        "Equivalente rato": equiv if species == "Humano" else mutation,
        "Posição humana": human_pos,
        "Posição rato": mouse_pos,
        "Domínio": get_domain(human_pos),
        "Classificação funcional": classify(score),
        "Score funcional": f"{score}/10",
        "Potencial translacional": translational["level"],
        "Score translacional": f"{translational['score']}/10",
        "Risco translacional": translational["risk"],
        "Cancros associados": ", ".join(db["cancers"]),
        "Fenótipos": ", ".join(db["phenotypes"]),
        "Artigo": db.get("article", "Não disponível"),
    }


def analyze_multiple_mutations(mutations_text, default_species="Humano"):
    items = [
        x.strip().upper()
        for x in re.split(r"[,;\n ]+", mutations_text)
        if x.strip()
    ]

    rows = []
    errors = []

    for mut in items:
        try:
            inferred_species = infer_species_from_mutation(mut, default_species)
            row = analyze_variant_summary(mut, inferred_species)
            rows.append(row)
        except Exception as e:
            errors.append({"Mutação": mut, "Erro": str(e)})

    return pd.DataFrame(rows), errors


def plot_protein_map(mut_pos, mut_name):
    fig, ax = plt.subplots(figsize=(8, 1.8), dpi=100)

    ax.add_patch(
        patches.Rectangle(
            (1, 0.46),
            393,
            0.18,
            edgecolor="black",
            facecolor="lightgrey",
            alpha=0.5
        )
    )

    for d in DOMINIOS:
        rect = patches.Rectangle(
            (d["inicio"], 0.4),
            d["fim"] - d["inicio"],
            0.3,
            edgecolor="black",
            facecolor=d["cor"],
            alpha=0.85
        )
        ax.add_patch(rect)
        ax.text(
            (d["inicio"] + d["fim"]) / 2,
            0.55,
            d["nome"],
            ha="center",
            va="center",
            fontsize=7,
            fontweight="bold"
        )

    ax.annotate(
        mut_name,
        xy=(mut_pos, 0.62),
        xytext=(mut_pos, 0.1),
        arrowprops=dict(facecolor="red", width=1, headwidth=6),
        ha="center",
        fontsize=8,
        color="red"
    )

    ax.set_xlim(0, 400)
    ax.set_ylim(0, 1)
    ax.axis("off")
    plt.tight_layout()

    return fig


def generate_report(mutation, pos, clinvar, score, details, species, equiv, human_pos):
    canonical = canonical_human_mutation(mutation, species)
    db = enrich_variant(mutation, species, human_pos)

    article = db.get("article", "Não disponível")
    article_desc = db.get("article_desc", "esta mutação específica")
    treatments = db.get("treatments", ["Não disponível"])

    table = "\n".join([f"{d[0]} | {d[1]} | {d[2]}" for d in details])

    translational = assess_translational_potential(mutation, species, human_pos, equiv)
    trans_table = "\n".join([
        f"{c[0]} | {c[1]} | {c[2]}"
        for c in translational["criteria"]
    ])

    mouse_pos = pos if species == "Rato" else map_position(pos, from_mouse=False)

    return f"""RELATÓRIO DE ANÁLISE - p53

Mutação Analisada: {mutation}
Mutação humana usada para interpretação biológica: {canonical}
Posição Original: {pos}
Domínio: {get_domain(human_pos)}
Espécie de Origem: {species} ({CHROMOSOME_MAP[species]})

MAPEAMENTO INTERESPÉCIES
Equivalente em Rato: {equiv if species == "Humano" else mutation} | Posição: {mouse_pos} | Cromossoma: {CHROMOSOME_MAP["Rato"]}
Equivalente em Humano: {mutation if species == "Humano" else equiv} | Posição: {human_pos} | Cromossoma: {CHROMOSOME_MAP["Humano"]}

Cancros associados: {", ".join(db["cancers"])}
Fenótipos: {", ".join(db["phenotypes"])}
Contextos tumorais descritos: {", ".join(db["expression"])}
Frequência (gnomAD): {db["gnomad_freq"]}

Modelo de rato: {db["mouse_model"]}
Ensaios clínicos: {db["clinical_trials"]}
Estratégias terapêuticas descritas/investigadas: {", ".join(treatments)}

Dados clínicos: {clinvar if clinvar else "Não disponível"}

SCORE
{table}

Score final: {score}/10
Classificação: {classify(score)}

POTENCIAL TRANSLACIONAL RATO-HUMANO
Score translacional: {translational["score"]}/10
Nível: {translational["level"]}
Risco translacional: {translational["risk"]}

{trans_table}

Interpretação: {translational["interpretation"]}

FONTES
• ClinVar: Fornece a significância clínica, patogenicidade e fenótipos quando disponíveis.
• gnomAD: Fornece a frequência da mutação em populações humanas quando ficheiro local está disponível.
• UniProt: Fornece sequência proteica e permite anotação de domínios funcionais.
• PubMed/literatura aberta: Suporta artigos, tratamentos e interpretação funcional incluída na base curada.
• MGI / Alliance Genome: Suporta modelos de rato e ortologia quando estes dados são adicionados à base curada.
• COSMIC: Não é redistribuído nem exposto nesta aplicação devido a restrições de licenciamento.

ARTIGO
Se quiser mais informação, consulte: {article}
Este artigo aborda detalhadamente {article_desc}.

LIMITAÇÕES DO ESTUDO
• A classificação é heurística e não tem validade diagnóstica.
• A avaliação translacional estima racional biológico, mas não prevê eficácia clínica humana.
• A interpretação depende da base curada local e dos ficheiros ClinVar/gnomAD disponíveis.
• A equivalência humano-rato é aproximada e baseada em alinhamento/tabela manual.
• As estratégias terapêuticas listadas são informativas e não constituem recomendação clínica.
• Para desenho de ensaio clínico seriam necessários dados de dose, toxicidade, farmacocinética, farmacodinâmica, tipo tumoral, co-mutações e validação experimental adicional."""