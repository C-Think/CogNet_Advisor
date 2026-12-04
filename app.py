"""
CogNet Advisor — research prototype
Hybrid learner-centred cognitive graph + course recommendation.
Run: streamlit run CogNet_Advisor.py

Important:
- FSLSM results are preference indicators, not measures of ability.
- The causal module is exploratory and requires a defensible identification strategy.
- Topic attention is a model-derived allocation, not measured topic mastery.
"""

from __future__ import annotations

import os
import re
import json
import uuid
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt

from dotenv import load_dotenv
from neo4j import GraphDatabase
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from econml.dml import LinearDML
    ECONML_AVAILABLE = True
except Exception:
    ECONML_AVAILABLE = False

try:
    from langchain_openai import ChatOpenAI
    LANGCHAIN_AVAILABLE = True
except Exception:
    LANGCHAIN_AVAILABLE = False

# ---------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "CogNet_Advisory_Data.csv"
load_dotenv(BASE_DIR / ".env")

st.set_page_config(page_title="CogNet Advisor", page_icon="🧠", layout="wide")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

NEO4J_URI = os.getenv("NEO4J_URI", "neo4j+s://9ae1c4f6.databases.neo4j.io")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", os.getenv("NEO4J_USER", "9ae1c4f6"))
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "wsKq90h82w498uW5I11x47pqYJNC4OX3u3GOelbtAxc")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "9ae1c4f6")

# ---------------------------------------------------------------------
# 2. FSLSM 44-item questionnaire
# Each item is (question, dimension, pole represented by option a).
# The item wording below is a concise paraphrase for this prototype.
# Verify the official ILS wording and scoring key before research use.
# ---------------------------------------------------------------------

FSLSM_QUESTIONS = [
("I understand something better after I try it or think it through.", "ACT_REF", "a"),
("I prefer realistic information or innovative ideas.", "SEN_INT", "a"),
("I remember pictures or words better.", "VIS_VER", "a"),
("I understand details first or the overall structure first.", "SEQ_GLO", "a"),
("I learn by talking about material or thinking privately.", "ACT_REF", "a"),
("I prefer facts and real situations or theories and ideas.", "SEN_INT", "a"),
("I prefer diagrams and pictures or written/verbal explanations.", "VIS_VER", "a"),
("I understand the whole by assembling parts or by seeing the whole first.", "SEQ_GLO", "a"),
("In a study group I contribute actively or mostly listen.", "ACT_REF", "a"),
("I find facts or concepts easier to learn.", "SEN_INT", "a"),
("I focus on pictures/charts or written text.", "VIS_VER", "a"),
("I solve problems step-by-step or see the solution holistically.", "SEQ_GLO", "a"),
("I get to know classmates easily or rarely do so.", "ACT_REF", "a"),
("I prefer factual how-to reading or idea-oriented reading.", "SEN_INT", "a"),
("I prefer instructors using diagrams or verbal explanations.", "VIS_VER", "a"),
("I assemble story incidents to infer themes or see themes intuitively.", "SEQ_GLO", "a"),
("I start homework immediately or first reflect on the problem.", "ACT_REF", "a"),
("I prefer certainty or theoretical possibilities.", "SEN_INT", "a"),
("I remember what I see or what I hear.", "VIS_VER", "a"),
("I prefer sequential steps or an overall picture connecting subjects.", "SEQ_GLO", "a"),
("I prefer group study or studying alone.", "ACT_REF", "a"),
("I am careful with details or creative in my approach.", "SEN_INT", "a"),
("I prefer maps or written directions.", "VIS_VER", "a"),
("I learn at a regular pace or in sudden conceptual leaps.", "SEQ_GLO", "a"),
("I prefer trying things out or planning/thinking first.", "ACT_REF", "a"),
("I prefer direct statements or creative/indirect expression.", "SEN_INT", "a"),
("I remember a diagram's picture or what was said about it.", "VIS_VER", "a"),
("I focus on details first or the big picture first.", "SEQ_GLO", "a"),
("I remember what I have done or what I have thought about.", "ACT_REF", "a"),
("I master one established method or invent new methods.", "SEN_INT", "a"),
("I prefer charts/graphs or text summaries of data.", "VIS_VER", "a"),
("I write from beginning to end or assemble sections later.", "SEQ_GLO", "a"),
("I brainstorm in a group first or individually first.", "ACT_REF", "a"),
("I value sensible or imaginative qualities.", "SEN_INT", "a"),
("I remember people's appearance or what they said.", "VIS_VER", "a"),
("I stay focused on one subject or connect it to related subjects.", "SEQ_GLO", "a"),
("I am outgoing or reserved.", "ACT_REF", "a"),
("I prefer concrete or abstract course material.", "SEN_INT", "a"),
("I prefer television or reading for entertainment.", "VIS_VER", "a"),
("Lecture outlines are somewhat helpful or very helpful.", "SEQ_GLO", "a"),
("I like group homework or prefer individual homework.", "ACT_REF", "a"),
("I carefully repeat/check calculation steps or find checking tiresome.", "SEQ_GLO", "a"),
("I picture familiar places accurately or with difficulty.", "VIS_VER", "a"),
("In group problem-solving I focus on solution steps or consequences/applications.", "SEQ_GLO", "a"),
]

def compute_fslsm_profile(answer_indices: list[int]) -> dict[str, float]:
    totals = {"ACT_REF": 0, "SEN_INT": 0, "VIS_VER": 0, "SEQ_GLO": 0}
    counts = {"ACT_REF": 0, "SEN_INT": 0, "VIS_VER": 0, "SEQ_GLO": 0}
    for idx, selected in enumerate(answer_indices):
        _, dim, pole_a = FSLSM_QUESTIONS[idx]
        totals[dim] += 1 if selected == 0 else -1
        counts[dim] += 1
    # Convert each dimension's signed response average to [0,1].
    vals = {d: (totals[d] / max(counts[d], 1) + 1) / 2 for d in totals}
    visual, sensing, active, sequential = (
        vals["VIS_VER"], vals["SEN_INT"], vals["ACT_REF"], vals["SEQ_GLO"]
    )
    return {
        "visual": float(visual), "verbal": float(1-visual),
        "sensing": float(sensing), "intuitive": float(1-sensing),
        "active": float(active), "reflective": float(1-active),
        "sequential": float(sequential), "global": float(1-sequential),
    }

# ---------------------------------------------------------------------
# 3. LLM-assisted course/topic description (with deterministic fallback)
# ---------------------------------------------------------------------

def fallback_topics(course: str) -> list[dict]:
    return [
        {"name": f"{course}: Foundations", "relevance": 0.80, "visual_affinity": 0.65,
         "practical_affinity": 0.55, "structure_affinity": 0.75},
        {"name": f"{course}: Core Concepts", "relevance": 0.90, "visual_affinity": 0.60,
         "practical_affinity": 0.70, "structure_affinity": 0.80},
        {"name": f"{course}: Applications", "relevance": 0.85, "visual_affinity": 0.75,
         "practical_affinity": 0.90, "structure_affinity": 0.60},
    ]

def create_llm():
    if not LANGCHAIN_AVAILABLE or not OPENAI_API_KEY:
        return None
    try:
        return ChatOpenAI(model=OPENAI_MODEL, api_key=OPENAI_API_KEY, temperature=0.1)
    except Exception:
        return None

def generate_course_topics(course: str, llm) -> tuple[dict, list[dict], str]:
    """Return course feature scores, three topic nodes, and provenance label."""
    if llm is not None:
        prompt = f"""
Create a cautious academic-course profile for: {course}
Return ONLY valid JSON with this schema:
{{
 "C_vis": number from 0 to 1,
 "C_prac": number from 0 to 1,
 "C_struct": number from 0 to 1,
 "topics": [
  {{"name":"topic 1","relevance":0.0,"visual_affinity":0.0,"practical_affinity":0.0,"structure_affinity":0.0}},
  {{"name":"topic 2","relevance":0.0,"visual_affinity":0.0,"practical_affinity":0.0,"structure_affinity":0.0}},
  {{"name":"topic 3","relevance":0.0,"visual_affinity":0.0,"practical_affinity":0.0,"structure_affinity":0.0}}
 ]
}}
Use plausible syllabus topics. These are provisional estimates, not verified syllabus facts.
"""
        try:
            raw = llm.invoke(prompt).content
            match = re.search(r"\{.*\}", str(raw), re.S)
            obj = json.loads(match.group()) if match else {}
            topics = obj.get("topics", [])
            if len(topics) != 3:
                raise ValueError("LLM did not return exactly three topics")
            for t in topics:
                for k in ("relevance", "visual_affinity", "practical_affinity", "structure_affinity"):
                    t[k] = float(np.clip(t.get(k, 0.5), 0, 1))
            features = {
                "C_vis": float(np.clip(obj.get("C_vis", 0.5), 0, 1)),
                "C_prac": float(np.clip(obj.get("C_prac", 0.5), 0, 1)),
                "C_struct": float(np.clip(obj.get("C_struct", 0.5), 0, 1)),
            }
            return features, topics, "LLM-generated provisional course profile"
        except Exception:
            pass
    topics = fallback_topics(course)
    features = {
        "C_vis": float(np.mean([t["visual_affinity"] for t in topics])),
        "C_prac": float(np.mean([t["practical_affinity"] for t in topics])),
        "C_struct": float(np.mean([t["structure_affinity"] for t in topics])),
    }
    return features, topics, "Heuristic fallback; verify against official syllabus"

# ---------------------------------------------------------------------
# 4. Dataset loading and exploratory causal estimation
# ---------------------------------------------------------------------

REQUIRED_COLUMNS = [
    "visual", "sensing", "active", "global", "prior_gpa",
    "C_vis", "C_prac", "C_struct", "final_grade"
]

def load_research_dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH.name}")
    df = pd.read_csv(DATASET_PATH, on_bad_lines="skip", low_memory=False)
    aliases = {
        "Visual": "visual", "Sensing": "sensing", "Active": "active",
        "Global": "global", "GPA": "prior_gpa", "Final_Grade": "final_grade",
        "Course_Taken": "course_taken"
    }
    df = df.rename(columns=aliases)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {', '.join(missing)}")
    for c in REQUIRED_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=REQUIRED_COLUMNS).copy()
    for c in ["visual", "sensing", "active", "global", "C_vis", "C_prac", "C_struct"]:
        df[c] = df[c].clip(0, 1)
    return df

def estimate_course_effects(profile: dict, course_profiles: dict) -> tuple[dict, str, dict]:
    """
    Uses LinearDML only as an exploratory heterogeneous-effect estimator.
    It is not automatically a causal identification strategy.
    """
    df = load_research_dataset()
    if len(df) < 30:
        raise ValueError("At least 30 complete records are required for this exploratory DML run.")
    X_cols = ["visual", "sensing", "active", "global"]
    X = df[X_cols].to_numpy()
    T = df["C_vis"].to_numpy()
    Y = df["final_grade"].to_numpy()
    W = df[["prior_gpa", "C_prac", "C_struct"]].to_numpy()
    avg_t = float(np.mean(T))

    estimates = {}
    causal_model_status = "DML estimate unavailable"
    cate_model = None
    if ECONML_AVAILABLE and np.std(T) > 1e-6:
        try:
            cate_model = LinearDML(
                model_y=GradientBoostingRegressor(random_state=42),
                model_t=GradientBoostingRegressor(random_state=42),
                discrete_treatment=False,
                cv=3,
                random_state=42
            )
            cate_model.fit(Y, T, X=X, W=W)
            causal_model_status = (
                "Exploratory LinearDML estimates. Interpret causally only if "
                "consistency, positivity, conditional exchangeability, correct "
                "temporal ordering, and no important unmeasured confounding are defensible."
            )
        except Exception as exc:
            causal_model_status = f"DML could not be fitted: {exc}"

    x_student = np.array([[profile[k] for k in X_cols]])
    cate_at_student = None
    if cate_model is not None:
        try:
            cate_at_student = float(np.asarray(cate_model.effect(x_student, T0=avg_t, T1=avg_t + 0.1)).reshape(-1)[0])
        except Exception:
            cate_at_student = None

    for course, f in course_profiles.items():
        base_score = (
            0.35 * profile["visual"] * f["C_vis"]
            + 0.30 * profile["sensing"] * f["C_prac"]
            + 0.20 * profile["global"] * f["C_struct"]
            + 0.15 * profile["active"] * f["C_prac"]
        )
        # Keep this a compatibility score, not a predicted grade.
        compatibility = float(np.clip(base_score, 0, 1))
        ite = None
        if cate_at_student is not None:
            ite = float(cate_at_student * ((f["C_vis"] - avg_t) / 0.1))
        estimates[course] = {
            "compatibility": compatibility,
            "estimated_effect": ite,
            "dataset_mean_visual_course_score": avg_t,
        }

    return estimates, causal_model_status, {
        "n": len(df), "mean_grade": float(df["final_grade"].mean()),
        "dataset_mean_C_vis": avg_t
    }

def softmax_probabilities(scores: dict[str, float], temperature: float = 0.15) -> dict[str, float]:
    names = list(scores)
    vals = np.array([scores[n] for n in names], dtype=float)
    z = (vals - vals.max()) / max(temperature, 1e-6)
    ex = np.exp(z)
    p = ex / ex.sum()
    return {n: float(v) for n, v in zip(names, p)}

def calculate_topic_attention(profile: dict, topics: list[dict]) -> list[dict]:
    """Attention is normalized over the three topics within each course."""
    raw = []
    for topic in topics:
        score = (
            0.25 * topic["relevance"]
            + 0.25 * profile["visual"] * topic["visual_affinity"]
            + 0.25 * profile["sensing"] * topic["practical_affinity"]
            + 0.25 * profile["global"] * topic["structure_affinity"]
        )
        raw.append(max(score, 1e-6))
    weights = np.asarray(raw) / np.sum(raw)
    output = []
    for topic, weight in zip(topics, weights):
        item = dict(topic)
        item["attention_weight"] = float(weight)
        output.append(item)
    return output

# ---------------------------------------------------------------------
# 5. Neo4j Aura persistence — no destructive database-wide operations
# ---------------------------------------------------------------------

def get_neo4j_driver():
    if not all([NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD]):
        raise RuntimeError(
            "Neo4j is not configured. Set NEO4J_URI, NEO4J_USERNAME, "
            "NEO4J_PASSWORD and NEO4J_DATABASE in .env."
        )
    return GraphDatabase.driver(
        NEO4J_URI,
        auth=(NEO4J_USERNAME, NEO4J_PASSWORD),
        max_connection_lifetime=3600
    )

def persist_cognitive_graph(
    student_id: str, student_name: str, profile: dict,
    course_data: dict, recommended_course: str, metadata: dict
) -> None:
    driver = get_neo4j_driver()
    try:
        driver.verify_connectivity()
        with driver.session(database=NEO4J_DATABASE) as session:
            session.run("""
                MERGE (s:Student {student_id: $student_id})
                SET s.display_name = $student_name,
                    s.updated_at = datetime(),
                    s.country = $country,
                    s.degree = $degree,
                    s.academic_year = $academic_year
            """, student_id=student_id, student_name=student_name,
                 country=metadata.get("country"), degree=metadata.get("degree"),
                 academic_year=str(metadata.get("academic_year")))

            session.run("""
                MATCH (s:Student {student_id: $student_id})
                UNWIND $dimensions AS d
                MERGE (p:CognitiveDimension {name: d.name})
                MERGE (s)-[r:HAS_COGNITIVE_PROFILE]->(p)
                SET r.score = d.score, r.complement = d.complement,
                    r.updated_at = datetime()
            """, student_id=student_id, dimensions=[
                {"name": "Visual", "score": profile["visual"], "complement": profile["verbal"]},
                {"name": "Sensing", "score": profile["sensing"], "complement": profile["intuitive"]},
                {"name": "Active", "score": profile["active"], "complement": profile["reflective"]},
                {"name": "Global", "score": profile["global"], "complement": profile["sequential"]},
            ])

            for course_name, data in course_data.items():
                session.run("""
                    MATCH (s:Student {student_id: $student_id})
                    MERGE (c:Course {course_key: $course_key})
                    SET c.name = $course_name,
                        c.C_vis = $c_vis, c.C_prac = $c_prac, c.C_struct = $c_struct,
                        c.compatibility = $compatibility,
                        c.selection_probability = $probability,
                        c.estimated_effect = $estimated_effect,
                        c.source = $source,
                        c.updated_at = datetime()
                    MERGE (s)-[r:CONSIDERS]->(c)
                    SET r.probability = $probability,
                        r.compatibility = $compatibility,
                        r.is_recommended = $is_recommended
                """, student_id=student_id,
                     course_key=hashlib.sha256(course_name.lower().encode()).hexdigest()[:20],
                     course_name=course_name, c_vis=data["features"]["C_vis"],
                     c_prac=data["features"]["C_prac"], c_struct=data["features"]["C_struct"],
                     compatibility=data["compatibility"], probability=data["probability"],
                     estimated_effect=data.get("estimated_effect"), source=data["source"],
                     is_recommended=(course_name == recommended_course))

                for topic in data["topics"]:
                    topic_key = hashlib.sha256(
                        f"{course_name}|{topic['name']}".lower().encode()
                    ).hexdigest()[:24]
                    session.run("""
                        MATCH (c:Course {course_key: $course_key})
                        MERGE (t:Topic {topic_key: $topic_key})
                        SET t.name = $topic_name,
                            t.relevance = $relevance,
                            t.visual_affinity = $visual_affinity,
                            t.practical_affinity = $practical_affinity,
                            t.structure_affinity = $structure_affinity,
                            t.updated_at = datetime()
                        MERGE (c)-[r:INCLUDES_TOPIC]->(t)
                        SET r.attention_weight = $attention
                    """, course_key=hashlib.sha256(course_name.lower().encode()).hexdigest()[:20],
                         topic_key=topic_key, topic_name=topic["name"],
                         relevance=topic["relevance"],
                         visual_affinity=topic["visual_affinity"],
                         practical_affinity=topic["practical_affinity"],
                         structure_affinity=topic["structure_affinity"],
                         attention=topic["attention_weight"])

            session.run("""
                MATCH (s:Student {student_id: $student_id})
                MATCH (c:Course {course_key: $course_key})
                MERGE (s)-[r:RECOMMENDED]->(c)
                SET r.created_at = datetime()
            """, student_id=student_id,
                 course_key=hashlib.sha256(recommended_course.lower().encode()).hexdigest()[:20])
    finally:
        driver.close()

def fetch_student_graph(student_id: str) -> list[dict]:
    driver = get_neo4j_driver()
    try:
        with driver.session(database=NEO4J_DATABASE) as session:
            result = session.run("""
                MATCH (s:Student {student_id: $student_id})-[r:CONSIDERS]->(c:Course)
                OPTIONAL MATCH (c)-[it:INCLUDES_TOPIC]->(t:Topic)
                RETURN s.display_name AS student, c.name AS course,
                       c.selection_probability AS probability,
                       c.compatibility AS compatibility,
                       c.estimated_effect AS estimated_effect,
                       t.name AS topic, it.attention_weight AS attention
                ORDER BY probability DESC, attention DESC
            """, student_id=student_id)
            return [record.data() for record in result]
    finally:
        driver.close()

# ---------------------------------------------------------------------
# 6. Graph visualization
# ---------------------------------------------------------------------

def draw_hybrid_graph(student_name: str, profile: dict, course_data: dict, recommended: str):
    graph = nx.DiGraph()
    graph.add_node(student_name, kind="student")
    for label, key in [
        ("Visual", "visual"), ("Sensing", "sensing"),
        ("Active", "active"), ("Global", "global")
    ]:
        node = f"{label}\n{profile[key]:.2f}"
        graph.add_node(node, kind="dimension")
        graph.add_edge(student_name, node, label="profile")

    for course, data in course_data.items():
        cnode = f"{course}\nP={data['probability']:.2f}"
        graph.add_node(cnode, kind="course", recommended=(course == recommended))
        for label, key in [("Visual", "visual"), ("Sensing", "sensing"),
                           ("Active", "active"), ("Global", "global")]:
            dim_node = next(n for n, d in graph.nodes(data=True)
                            if d.get("kind") == "dimension" and n.startswith(label + "\n"))
            graph.add_edge(dim_node, cnode, label="match")
        for topic in data["topics"]:
            tnode = f"{topic['name']}\nα={topic['attention_weight']:.2f}"
            graph.add_node(tnode, kind="topic")
            graph.add_edge(cnode, tnode, label="attention")

    pos = nx.spring_layout(graph, seed=17, k=1.25, iterations=100)
    fig, ax = plt.subplots(figsize=(17, 11))
    kinds = nx.get_node_attributes(graph, "kind")
    colors = {"student": "#66B3FF", "dimension": "#FFC857",
              "course": "#83C5BE", "topic": "#D8C4F1"}
    for kind, color in colors.items():
        nodes = [n for n in graph.nodes if kinds.get(n) == kind]
        if nodes:
            nx.draw_networkx_nodes(graph, pos, nodelist=nodes, node_color=color,
                                   node_size=2500 if kind != "topic" else 1600,
                                   edgecolors="#333333", linewidths=1.1, ax=ax)
    nx.draw_networkx_edges(graph, pos, arrows=True, arrowsize=14, alpha=0.55, ax=ax)
    nx.draw_networkx_labels(graph, pos, font_size=7, font_weight="bold", ax=ax)
    ax.set_title("CogNet-CAI Hybrid Learner-Centred Cognitive Graph", fontsize=15)
    ax.axis("off")
    fig.tight_layout()
    return fig

# ---------------------------------------------------------------------
# 7. Streamlit user interface
# ---------------------------------------------------------------------

def init_state():
    defaults = {
        "assessment_started": False, "profile": None, "student_id": None,
        "course_data": None, "recommended": None, "analysis_done": False,
        "student_name": "Student", "country": "Pakistan",
        "degree": "BS Computer Science", "academic_year": 2026,
        "university": "", "courses": ["Artificial Intelligence", "Computer Networks", "Data Science"]
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

def main():
    init_state()
    st.title("🧠 CogNet Advisor")
    st.caption("Hybrid cognitive graph-based personalized course recommendation using FSLSM, topic attention and exploratory causal estimation.")

    llm = create_llm()

    with st.sidebar:
        st.header("Learner profile")
        name = st.text_input("Student name", st.session_state.student_name)
        country = st.selectbox("Country", ["Pakistan", "USA", "UK", "Canada", "Other"])
        degree = st.selectbox("Degree", ["BS Computer Science", "BS Software Engineering", "BS Data Science", "Other"])
        year = st.number_input("Academic year", min_value=2000, max_value=2100, value=2026)
        university = st.text_input("University (optional)", "")
        st.header("Courses to compare")
        course_inputs = [
            st.text_input(f"Course {i+1}", value)
            for i, value in enumerate(st.session_state.courses)
        ]
        courses = list(dict.fromkeys([c.strip() for c in course_inputs if c.strip()]))
        st.caption("The prototype creates three provisional topic nodes for each course.")
        start = st.button("Start / Reset Assessment", type="primary", use_container_width=True)

    if start:
        st.session_state.update({
            "assessment_started": True, "profile": None, "student_id": str(uuid.uuid4()),
            "course_data": None, "recommended": None, "analysis_done": False,
            "student_name": name, "country": country, "degree": degree,
            "academic_year": year, "university": university, "courses": courses
        })
        st.rerun()

    if not st.session_state.assessment_started:
        st.info("Enter learner details and courses in the sidebar, then start the assessment.")
        with st.expander("Research model overview"):
            st.markdown("""
            - FSLSM questionnaire → normalized learner preference profile.
            - Course profiles → provisional course-level feature scores.
            - Topic attention → normalized weights across three topics per course.
            - Course probability → softmax distribution across the candidate courses.
            - Neo4j Aura → persistent student-centred graph.
            """)
        return

    st.subheader("FSLSM questionnaire")
    st.warning("This is a research prototype questionnaire. Verify the official ILS instrument, item wording, and scoring key before collecting or publishing research data.")
    with st.form("fslsm_assessment"):
        answers = []
        for i, (question, _, _) in enumerate(FSLSM_QUESTIONS):
            choice = st.radio(
                f"Q{i+1}. {question}",
                ["Option A", "Option B"],
                horizontal=True,
                key=f"fslsm_{st.session_state.student_id}_{i}"
            )
            answers.append(0 if choice == "Option A" else 1)
        submitted = st.form_submit_button("Submit assessment", type="primary")

    if submitted:
        st.session_state.profile = compute_fslsm_profile(answers)
        st.success("Assessment profile calculated.")
        st.rerun()

    if st.session_state.profile is None:
        return

    profile = st.session_state.profile
    st.subheader("Learner cognitive profile")
    pcols = st.columns(4)
    for col, (label, key) in zip(pcols, [
        ("Visual", "visual"), ("Sensing", "sensing"),
        ("Active", "active"), ("Global", "global")
    ]):
        col.metric(label, f"{profile[key]:.3f}")

    if st.button("Run course analysis and build cognitive graph", type="primary"):
        if not courses:
            st.error("Enter at least one course in the sidebar.")
            return
        with st.spinner("Generating course profiles, topic attention and probabilities..."):
            course_data = {}
            for course in courses:
                features, topics, source = generate_course_topics(course, llm)
                topics = calculate_topic_attention(profile, topics)
                compatibility = (
                    0.35 * profile["visual"] * features["C_vis"]
                    + 0.30 * profile["sensing"] * features["C_prac"]
                    + 0.20 * profile["global"] * features["C_struct"]
                    + 0.15 * profile["active"] * features["C_prac"]
                )
                course_data[course] = {
                    "features": features, "topics": topics,
                    "source": source, "compatibility": float(compatibility)
                }

            probabilities = softmax_probabilities({
                c: d["compatibility"] for c, d in course_data.items()
            })
            for course in course_data:
                course_data[course]["probability"] = probabilities[course]
                course_data[course]["estimated_effect"] = None

            causal_status = "Not run. Dataset or EconML dependency may be unavailable."
            dataset_summary = {}
            try:
                estimates, causal_status, dataset_summary = estimate_course_effects(profile, {
                    c: d["features"] for c, d in course_data.items()
                })
                for course, estimate in estimates.items():
                    course_data[course]["estimated_effect"] = estimate["estimated_effect"]
                    course_data[course]["compatibility"] = estimate["compatibility"]
                probabilities = softmax_probabilities({
                    c: d["compatibility"] for c, d in course_data.items()
                })
                for course in course_data:
                    course_data[course]["probability"] = probabilities[course]
            except Exception as exc:
                causal_status = f"Exploratory DML not run: {exc}"

            recommended = max(course_data, key=lambda c: course_data[c]["probability"])
            st.session_state.course_data = course_data
            st.session_state.recommended = recommended
            st.session_state.causal_status = causal_status
            st.session_state.dataset_summary = dataset_summary
            st.session_state.analysis_done = True

            try:
                persist_cognitive_graph(
                    st.session_state.student_id, st.session_state.student_name,
                    profile, course_data, recommended,
                    {"country": st.session_state.country,
                     "degree": st.session_state.degree,
                     "academic_year": st.session_state.academic_year}
                )
                st.session_state.neo4j_status = "Successfully saved to Neo4j Aura."
            except Exception as exc:
                st.session_state.neo4j_status = f"Neo4j save failed: {exc}"
            st.rerun()

    if st.session_state.analysis_done:
        data = st.session_state.course_data
        recommended = st.session_state.recommended
        st.divider()
        st.header("Recommendation results")
        st.success(f"Recommended course: **{recommended}**")
        rows = []
        for course, item in sorted(data.items(), key=lambda kv: kv[1]["probability"], reverse=True):
            rows.append({
                "Course": course,
                "Selection probability": item["probability"],
                "Compatibility score": item["compatibility"],
                "Estimated effect (exploratory)": item["estimated_effect"],
                "Course profile source": item["source"]
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        st.subheader("Hybrid cognitive graph")
        fig = draw_hybrid_graph(st.session_state.student_name, profile, data, recommended)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.subheader("Topic attention weights")
        for course, item in data.items():
            with st.expander(course):
                st.dataframe(pd.DataFrame([
                    {"Topic": t["name"], "Attention weight": t["attention_weight"],
                     "Relevance": t["relevance"]}
                    for t in item["topics"]
                ]), use_container_width=True)

        st.subheader("Neo4j Aura persistence")
        st.write(st.session_state.get("neo4j_status", "Not saved."))
        st.code(
            f"MATCH (s:Student {{student_id: '{st.session_state.student_id}'}})"
            "\nOPTIONAL MATCH (s)-[r]->(n)"
            "\nRETURN s, r, n",
            language="cypher"
        )

        st.subheader("Causal analysis status and limitations")
        st.info(st.session_state.get("causal_status", "Not available."))
        if st.session_state.get("dataset_summary"):
            st.json(st.session_state.dataset_summary)
        st.caption(
            "Course probabilities are normalized model scores over the courses entered in this assessment; "
            "they are not calibrated probabilities of academic success. Topic attention is a relative "
            "allocation over the three generated topics. Estimated effects are exploratory and should "
            "not be reported as causal findings without a validated identification design."
        )

        if st.button("Start a new assessment"):
            for key in ["assessment_started", "profile", "student_id", "course_data",
                        "recommended", "analysis_done"]:
                st.session_state[key] = False if key in ["assessment_started", "analysis_done"] else None
            st.rerun()

if __name__ == "__main__":
    main()
