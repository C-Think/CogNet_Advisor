import os, json, re, math, hashlib, textwrap, warnings
from pathlib import Path
from io import BytesIO
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from urllib.parse import quote_plus, urlparse

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import streamlit as st

# Optional research/deployment dependencies: app remains usable if a component is absent.
try:
    from neo4j import GraphDatabase
except Exception:
    GraphDatabase = None
try:
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.vectorstores import Chroma
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.messages import SystemMessage, HumanMessage
    from langchain_core.output_parsers import StrOutputParser
    LANGCHAIN_OK = True
except Exception:
    LANGCHAIN_OK = False
try:
    from econml.dml import LinearDML
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.model_selection import KFold
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    ECONML_OK = True
except Exception:
    ECONML_OK = False
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
try:
    from ddgs import DDGS
except Exception:
    DDGS = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, 'cache')
os.makedirs(CACHE_DIR, exist_ok=True)
LOGO_PATH = os.path.join(BASE_DIR, 'CognetAdvisor.png')
if not os.path.exists(LOGO_PATH): LOGO_PATH = None
DATASET_PATH = os.path.join(BASE_DIR, 'CogNet_Advisory_Data.csv')
DEFAULT_MODEL = 'gpt-6-luna'
FALLBACK_MODEL = 'gpt-3.5-turbo'


def get_config(name, default=None):
    try:
        value = st.secrets.get(name)
        if value not in (None, ''): return str(value)
    except Exception: pass
    return os.getenv(name, default)

NEO4J_URI = get_config('NEO4J_URI')
NEO4J_USER = get_config('NEO4J_USERNAME') or get_config('NEO4J_USER')
NEO4J_PASSWORD = get_config('NEO4J_PASSWORD')
NEO4J_DATABASE = get_config('NEO4J_DATABASE')


def load_api_key():
    return get_config('OPENAI_API_KEY')

def get_model_name():
    return get_config('OPENAI_MODEL', DEFAULT_MODEL)

def build_llm(api_key=None):
    if not LANGCHAIN_OK or not (api_key or load_api_key()): return None, 'Deterministic fallback (no LLM configured)'
    try:
        model = get_model_name()
        client = ChatOpenAI(model=model, api_key=api_key or load_api_key(), temperature=0.2)
        return client, model
    except Exception as exc:
        st.warning(f'LLM unavailable; deterministic extraction will be used. Details: {exc}')
        return None, 'Deterministic fallback'

def check_password() -> bool:
    stored = get_config('APP_PASSWORD')
    if not stored: return True
    if st.session_state.get('password_correct'): return True
    def verify():
        st.session_state.password_correct = st.session_state.get('password_input') == stored
    st.text_input('🔒 Enter Access Password', type='password', key='password_input', on_change=verify)
    if st.session_state.get('password_correct'): return True
    st.info('Enter the application password to continue.')
    return False

# ==========================================
# SECTION 2: SOURCE DETECTION & INTERNATIONAL RESOURCES
# ==========================================
def get_country_domains(country: str) -> List[str]:
    domains = {'Pakistan':['.pk','.edu.pk'], 'USA':['.edu','.us'], 'UK':['.ac.uk','.uk'], 'Canada':['.ca'], 'Australia':['.edu.au','.au'], 'India':['.ac.in','.in'], 'Germany':['.de'], 'France':['.fr'], 'Other':[]}
    return domains.get(country, [])

def clean_source_url(url: str) -> str:
    return (url or '').replace('Scraped from ', '').strip()

def detect_course_source(source_url: str, student_country: str, student_university: str = None) -> Tuple[str, str]:
    url = clean_source_url(source_url)
    if not url or url.lower() in {'unknown','semantic estimation','fallback'}: return 'semantic', 'Semantic estimation (not externally verified)'
    host = urlparse(url).netloc.lower()
    local_domains = get_country_domains(student_country)
    if any(d in host for d in local_domains): return 'regional', f'Regional source ({student_country})'
    return 'international', 'International / foreign source'

def get_course_content_comparison(course_name: str, source_type: str, features: Dict) -> Dict:
    defaults = {'regional': {'format':'University syllabus / course page','structure':'Source-dependent','learning_style':'Source-derived'}, 'international': {'format':'International university / MOOC course page','structure':'Source-dependent','learning_style':'Source-derived'}, 'semantic': {'format':'No verified syllabus found','structure':'Estimated','learning_style':'Estimated'}}
    return defaults.get(source_type, defaults['semantic'])

def get_learning_resources_with_urls(course_name: str) -> Dict[str, List[Tuple[str, str]]]:
    q = quote_plus(course_name)
    return {'Coursera':[(f'{course_name} courses', f'https://www.coursera.org/search?query={q}')], 'edX':[(f'{course_name} courses', f'https://www.edx.org/search?q={q}')], 'FutureLearn':[(f'{course_name} courses', f'https://www.futurelearn.com/search?q={q}')], 'MIT OpenCourseWare':[(f'{course_name} materials', f'https://ocw.mit.edu/search/?q={q}')], 'OpenLearn':[(f'{course_name} courses', f'https://www.open.edu/openlearn/search-results?search={q}')]} 

def discover_international_courses(course_name: str, max_results: int = 6) -> List[Dict]:
    """Find foreign course pages via DDGS when installed; otherwise return transparent platform search links."""
    found=[]
    if DDGS:
        queries=[f'{course_name} course site:edu OR site:ac.uk OR site:edu.au', f'{course_name} online course Coursera edX FutureLearn']
        try:
            with DDGS() as ddgs:
                for q in queries:
                    for item in ddgs.text(q, max_results=max_results):
                        url=item.get('href') or item.get('url')
                        if url and url.startswith('http'):
                            found.append({'title':item.get('title') or course_name,'url':url,'snippet':item.get('body',''),'source':'Web search result'})
                    if len(found)>=max_results: break
        except Exception: pass
    if found: return found[:max_results]
    return [{'title':v[0], 'url':v[1], 'snippet':'Platform search link; individual course not yet verified.', 'source':k} for k,vals in get_learning_resources_with_urls(course_name).items() for v in vals]

# ==========================================
# SECTION 3: FULL FSLSM QUESTION BANK
# ==========================================
FSLSM_QUESTIONS = [
    ("I understand something better after I (a) try it out. (b) think it through.", "ACT_REF", "a"),
    ("I would rather be considered (a) realistic. (b) innovative.", "SEN_INT", "a"),
    ("When I think about what I did yesterday, I am most likely to get (a) a picture. (b) words.", "VIS_VER", "a"),
    ("I tend to (a) understand details of a subject but may be fuzzy about its overall structure. (b) understand the overall structure but may be fuzzy about details.", "SEQ_GLO", "a"),
    ("When I am learning something new, it helps me to (a) talk about it. (b) think about it.", "ACT_REF", "a"),
    ("If I were a teacher, I would rather teach a course (a) that deals with facts and real life situations. (b) that deals with ideas and theories.", "SEN_INT", "a"),
    ("I prefer to get new information in (a) pictures, diagrams, graphs, or maps. (b) written directions or verbal information.", "VIS_VER", "a"),
    ("Once I understand (a) all the parts, I understand the whole thing. (b) the whole thing, I see how the parts fit.", "SEQ_GLO", "a"),
    ("In a study group working on difficult material, I am more likely to (a) jump in and contribute ideas. (b) sit back and listen.", "ACT_REF", "a"),
    ("I find it easier (a) to learn facts. (b) to learn concepts.", "SEN_INT", "a"),
    ("In a book with lots of pictures and charts, I am likely to (a) look over the pictures and charts carefully. (b) focus on the written text.", "VIS_VER", "a"),
    ("When I solve math problems (a) I usually work my way to the solutions one step at a time. (b) I often just see the solutions but then have to struggle to figure out the steps to get to them.", "SEQ_GLO", "a"),
    ("In classes I have taken (a) I have usually gotten to know many of the students. (b) I have rarely gotten to know many of the students.", "ACT_REF", "a"),
    ("In reading nonfiction, I prefer (a) something that teaches me new facts or tells me how to do something. (b) something that gives me new ideas to think about.", "SEN_INT", "a"),
    ("I like teachers (a) who put a lot of diagrams on the board. (b) who spend a lot of time explaining.", "VIS_VER", "a"),
    ("When I'm analyzing a story or a novel (a) I think of the incidents and try to put them together to figure out the themes. (b) I just know what the themes are when I finish reading and then I have to go back and find the incidents that demonstrate them.", "SEQ_GLO", "a"),
    ("When I start a homework problem, I am more likely to (a) start working on the solution immediately. (b) try to fully understand the problem first.", "ACT_REF", "a"),
    ("I prefer the idea of (a) certainty. (b) theory.", "SEN_INT", "a"),
    ("I remember best (a) what I see. (b) what I hear.", "VIS_VER", "a"),
    ("It is more important to me that an instructor (a) lay out the material in clear sequential steps. (b) give me an overall picture and relate the material to other subjects.", "SEQ_GLO", "a"),
    ("I prefer to study (a) in a study group. (b) alone.", "ACT_REF", "a"),
    ("I am more likely to be considered (a) careful about the details of my work. (b) creative about how to do my work.", "SEN_INT", "a"),
    ("When I get directions to a new place, I prefer (a) a map. (b) written instructions.", "VIS_VER", "a"),
    ("I learn (a) at a fairly regular pace. If I study hard, I'll 'get it.' (b) in fits and starts. I'll be totally confused and then suddenly it all 'clicks.'", "SEQ_GLO", "a"),
    ("I would rather first (a) try things out. (b) think about how I'm going to do it.", "ACT_REF", "a"),
    ("When I am reading for enjoyment, I like writers to (a) clearly say what they mean. (b) say things in creative, interesting ways.", "SEN_INT", "a"),
    ("When I see a diagram or sketch in class, I am most likely to remember (a) the picture. (b) what the instructor said about it.", "VIS_VER", "a"),
    ("When considering a body of information, I am more likely to (a) focus on details and miss the big picture. (b) try to understand the big picture before getting into the details.", "SEQ_GLO", "a"),
    ("I more easily remember (a) something I have done. (b) something I have thought a lot about.", "ACT_REF", "a"),
    ("When I have to perform a task, I prefer to (a) master one way of doing it. (b) come up with new ways of doing it.", "SEN_INT", "a"),
    ("When someone is showing me data, I prefer (a) charts or graphs. (b) text summarizing the results.", "VIS_VER", "a"),
    ("When writing a paper, I am more likely to (a) work on the beginning and progress forward. (b) work on different parts and then order them.", "SEQ_GLO", "a"),
    ("When I have to work on a group project, I first want to (a) have 'group brainstorming'. (b) brainstorm individually and then come together.", "ACT_REF", "a"),
    ("I consider it higher praise to call someone (a) sensible. (b) imaginative.", "SEN_INT", "a"),
    ("When I meet people at a party, I am more likely to remember (a) what they looked like. (b) what they said about themselves.", "VIS_VER", "a"),
    ("When I am learning a new subject, I prefer to (a) stay focused on that subject. (b) try to make connections between that subject and related subjects.", "SEQ_GLO", "a"),
    ("I am more likely to be considered (a) outgoing. (b) reserved.", "ACT_REF", "a"),
    ("I prefer courses that emphasize (a) concrete material. (b) abstract material.", "SEN_INT", "a"),
    ("For entertainment, I would rather (a) watch television. (b) read a book.", "VIS_VER", "a"),
    ("Some teachers start their lectures with an outline. Such outlines are (a) somewhat helpful. (b) very helpful.", "SEQ_GLO", "a"),
    ("The idea of doing homework in groups with one grade (a) appeals to me. (b) does not appeal to me.", "ACT_REF", "a"),
    ("When I am doing long calculations, (a) I tend to repeat all my steps and check my work carefully. (b) I find checking my work tiresome.", "SEQ_GLO", "a"),
    ("I tend to picture places I have been (a) easily and fairly accurately. (b) with difficulty and without much detail.", "VIS_VER", "a"),
    ("When solving problems in a group, I would be more likely to (a) think of the steps in the solution process. (b) think of possible consequences or applications of the solution.", "SEQ_GLO", "a"),
]

def extract_options(q_text):
    match = re.search(r'\(a\)\s*(.+?)\s*\(b\)\s*(.+)', q_text)
    if match: return match.group(1).strip(), match.group(2).strip()
    return "a", "b"

# ==========================================
# SECTION 4: UTILITIES & RAG / COURSE FEATURE EXTRACTION
# ==========================================
def safe_llm_call(chain, input_data):
    return chain.invoke(input_data)

def build_rag_from_pdf(pdf_path: str, embeddings):
    if not LANGCHAIN_OK or not os.path.exists(pdf_path): return None
    try:
        docs=PyPDFLoader(pdf_path).load()
        chunks=RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents(docs)
        return Chroma.from_documents(documents=chunks, embedding=embeddings) if chunks else None
    except Exception as exc:
        st.warning(f'PDF/RAG ingestion skipped: {exc}')
        return None

class BackgroundRAGPreparer:
    def __init__(self, llm, embeddings=None):
        self.llm, self.embeddings, self.course_features = llm, embeddings, {}
    def _extract_features_from_context(self, course, context):
        fallback={'C_vis':0.5,'C_prac':0.5,'C_struct':0.5,'credit_hours':'3+0'}
        if self.llm and LANGCHAIN_OK:
            try:
                prompt=ChatPromptTemplate.from_messages([SystemMessage(content='Assess course characteristics from supplied evidence. Return strict JSON with C_vis, C_prac, C_struct as values from 0 to 1 and three concise topics as a list.'), HumanMessage(content=f'Course: {course}\nEvidence: {context[:5000]}')])
                raw=(prompt|self.llm|StrOutputParser()).invoke({})
                match=re.search(r'\{.*\}',raw,re.S)
                if match:
                    data=json.loads(match.group()); fallback.update(data)
            except Exception: pass
        for k in ['C_vis','C_prac','C_struct']:
            try: fallback[k]=float(np.clip(float(fallback[k]),0,1))
            except Exception: fallback[k]=0.5
        fallback['credit_hours']=fallback.get('credit_hours','3+0')
        return fallback
    def run(self, country, degree, courses, university=None):
        for course in courses:
            sources=discover_international_courses(course, max_results=4)
            # Keep externally found links as candidate sources; feature scores are explicitly provisional unless source evidence is fetched.
            primary=next((x for x in sources if 'individual course not yet verified' not in x.get('snippet','').lower()), sources[0] if sources else {})
            context=' '.join([x.get('title','')+' '+x.get('snippet','') for x in sources]) or f'Course title: {course}'
            feats=self._extract_features_from_context(course,context)
            feats['source_url']=primary.get('url','Unknown')
            feats['source_title']=primary.get('title',course)
            feats['international_sources']=sources
            feats['topics']=self.generate_topics(course, context)
            self.course_features[course]=feats
        return self.course_features
    def generate_topics(self, course, context=''):
        if self.llm and LANGCHAIN_OK:
            try:
                prompt=ChatPromptTemplate.from_messages([SystemMessage(content='Generate exactly three distinct, concise academic topic titles for the named university course. Return only a JSON array of three strings.'),HumanMessage(content=f'Course: {course}\nContext: {context[:2000]}')])
                raw=(prompt|self.llm|StrOutputParser()).invoke({})
                match=re.search(r'\[.*\]',raw,re.S)
                arr=json.loads(match.group()) if match else []
                if len(arr)>=3: return [str(x) for x in arr[:3]]
            except Exception: pass
        return [f'{course}: Foundations',f'{course}: Core Concepts',f'{course}: Applications']

# ==========================================
# SECTION 5: FSLSM AGENT
# ==========================================
class FSLSMAgent:
    def __init__(self, llm): self.answers = []
    def compute_profile(self):
        s = {"ACT_REF": 0, "SEN_INT": 0, "VIS_VER": 0, "SEQ_GLO": 0}
        for dim, d in self.answers: s[dim] += d
        visual = max(0.0, min(1.0, (s["VIS_VER"] + 11) / 22.0))
        sensing = max(0.0, min(1.0, (s["SEN_INT"] + 11) / 22.0))
        active = max(0.0, min(1.0, (s["ACT_REF"] + 11) / 22.0))
        glob = max(0.0, min(1.0, (s["SEQ_GLO"] + 11) / 22.0))
        return {"visual": visual, "sensing": sensing, "active": active, "global": glob,
                "verbal": 1.0 - visual, "intuitive": 1.0 - sensing,
                "reflective": 1.0 - active, "sequential": 1.0 - glob}

def get_dominant_poles(profile):
    dims = {
        "Input": ("Visual", profile["visual"], "Verbal", profile["verbal"]),
        "Perception": ("Sensing", profile["sensing"], "Intuitive", profile["intuitive"]),
        "Processing": ("Active", profile["active"], "Reflective", profile["reflective"]),
        "Understanding": ("Global", profile["global"], "Sequential", profile["sequential"])
    }
    return {d: (p1, s1) if s1 >= s2 else (p2, s2) for d, (p1, s1, p2, s2) in dims.items()}

# ==========================================
# SECTION 5.5-7: HYBRID COGNITIVE GRAPH + NEO4J PERSISTENCE
# ==========================================
def softmax(values, temperature=1.0):
    x=np.asarray(list(values),dtype=float)/max(temperature,1e-6); x=x-np.max(x)
    e=np.exp(x); return e/e.sum() if e.sum() else np.ones_like(e)/len(e)

def compute_course_scores(profile, course_features, comparison_results=None):
    scores={}
    for cname, f in course_features.items():
        # Multi-dimensional alignment score: FSLSM input/perception/processing/understanding mapped to course affordances.
        alignment=(profile['visual']*f.get('C_vis',.5)+profile['sensing']*f.get('C_prac',.5)+profile['active']*f.get('C_prac',.5)+profile['global']*f.get('C_struct',.5))/4
        causal=(comparison_results or {}).get(cname,{}).get('ite',0.0)
        scores[cname]=0.85*alignment+0.15*float(np.clip(0.5+causal,0,1))
    probs=softmax(list(scores.values()))
    return {c:float(p) for c,p in zip(scores.keys(),probs)}, scores

@dataclass
class CognitiveGraph:
    V: List[str]
    E: List[Dict]
    X: Dict[str, List[float]]
    a: Dict[str, float]
    reasoning_trace: List[str]=field(default_factory=list)
    best_course: str=None
    student_name: str=None
    node_meta: Dict[str,Dict]=field(default_factory=dict)
    course_probabilities: Dict[str,float]=field(default_factory=dict)
    def add_reasoning_step(self,step): self.reasoning_trace.append(step)

def generate_comparative_cognitive_graph(student_name, profile, courses, course_features, comparison_results, best_course, country=None, degree=None, semester=None, university=None, n_steps=3, llm=None):
    probabilities,_=compute_course_scores(profile,course_features,comparison_results)
    cg=CognitiveGraph(V=[],E=[],X={},a={},best_course=best_course,student_name=student_name,course_probabilities=probabilities)
    def node(name,typ,features=None,attention=0.0):
        if name not in cg.V: cg.V.append(name)
        cg.node_meta[name]={'type':typ,**(features or {})}; cg.X[name]=[]; cg.a[name]=float(attention)
    node(student_name,'student',profile,1.0)
    dimension_map={'Visual':'visual','Sensing':'sensing','Active':'active','Global':'global'}
    for pole,key in dimension_map.items():
        val=float(profile.get(key,.5)); node(pole,'cognitive_dimension',{'score':val},val)
        cg.E.append({'from':student_name,'to':pole,'weight':val,'prob':val,'relation':'HAS_COGNITIVE_PROFILE'})
    for cname,feats in course_features.items():
        prob=probabilities[cname]; result=(comparison_results or {}).get(cname,{})
        node(cname,'course',{'probability':prob,'ite':result.get('ite',0),'predicted_grade':result.get('predicted_grade',None),'source_url':feats.get('source_url','')},prob)
        cg.E.append({'from':student_name,'to':cname,'weight':prob,'prob':prob,'ite':result.get('ite',0),'relation':'CONSIDERS','is_recommended_path':cname==best_course})
        for pole,key,feat_key in [('Visual','visual','C_vis'),('Sensing','sensing','C_prac'),('Active','active','C_prac'),('Global','global','C_struct')]:
            strength=float(profile.get(key,.5))*float(feats.get(feat_key,.5))
            cg.E.append({'from':pole,'to':cname,'weight':strength,'prob':strength,'relation':'COGNITIVE_ALIGNMENT','is_recommended_path':cname==best_course})
        topics=feats.get('topics') or [f'{cname}: Foundations',f'{cname}: Core Concepts',f'{cname}: Applications']
        rel=np.array([0.80,0.90,0.85],dtype=float)
        # Topic attention combines relevance with learner cognitive match; normalize within each course.
        topic_raw=rel*np.array([0.5+0.5*profile['visual'],0.5+0.5*profile['sensing'],0.5+0.5*profile['active']])
        att=topic_raw/topic_raw.sum()
        for i,topic in enumerate(topics[:3]):
            tname=f'{cname} :: {topic}'
            node(tname,'topic',{'course':cname,'relevance':float(rel[i]),'attention_weight':float(att[i])},float(att[i]))
            cg.E.append({'from':cname,'to':tname,'weight':float(att[i]),'prob':float(att[i]),'relation':'INCLUDES_TOPIC','is_recommended_path':cname==best_course})
    cg.add_reasoning_step('Learner profile encoded as four normalized FSLSM dimensions.')
    cg.add_reasoning_step('Course probabilities are softmax-normalized comparative recommendation scores, not calibrated success probabilities.')
    cg.add_reasoning_step('Three topic nodes per course are weighted by relevance and learner alignment.')
    cg.add_reasoning_step(f'Recommended course: {best_course}.')
    return cg

def visualize_comparative_cognitive_graph(cg, profile=None, comparison_results=None, title='CogNet Hybrid Cognitive Graph', **kwargs):
    G=nx.DiGraph()
    for n in cg.V: G.add_node(n,**cg.node_meta.get(n,{}),attention=cg.a.get(n,0))
    for e in cg.E: G.add_edge(e['from'],e['to'],**e)
    # Hierarchical positions: student, dimensions, courses, topics.
    layers={'student':[],'cognitive_dimension':[],'course':[],'topic':[]}
    for n,d in G.nodes(data=True): layers.setdefault(d.get('type','topic'),[]).append(n)
    pos={}
    for layer,x in [('student',0),('cognitive_dimension',2),('course',4),('topic',6)]:
        nodes=layers.get(layer,[]); ys=np.linspace(max(1,len(nodes)-1)/2,-max(1,len(nodes)-1)/2,len(nodes)) if nodes else []
        for n,y in zip(nodes,ys): pos[n]=(x,float(y))
    fig,ax=plt.subplots(figsize=(19,12))
    colors={'student':'#4C9BE8','cognitive_dimension':'#F2B84B','course':'#79BFA1','topic':'#D9DDE5'}
    sizes={'student':2600,'cognitive_dimension':1800,'course':2100,'topic':1000}
    for typ,nodes in layers.items():
        if nodes: nx.draw_networkx_nodes(G,pos,nodelist=nodes,node_color=colors.get(typ,'#ddd'),node_size=sizes.get(typ,900),edgecolors='#333',linewidths=1.0,ax=ax)
    recommended=[(u,v) for u,v,d in G.edges(data=True) if d.get('is_recommended_path')]
    other=[(u,v) for u,v,d in G.edges(data=True) if not d.get('is_recommended_path')]
    if other: nx.draw_networkx_edges(G,pos,edgelist=other,edge_color='#A0A0A0',alpha=.55,arrows=True,arrowsize=10,width=1.0,ax=ax)
    if recommended: nx.draw_networkx_edges(G,pos,edgelist=recommended,edge_color='#16834A',width=2.6,arrows=True,arrowsize=14,ax=ax)
    labels={n:(n if len(n)<30 else n[:27]+'…') for n in G.nodes}
    nx.draw_networkx_labels(G,pos,labels=labels,font_size=7,ax=ax)
    edge_labels={(u,v):f"{d.get('weight',0):.2f}" for u,v,d in G.edges(data=True) if d.get('relation') in ('CONSIDERS','INCLUDES_TOPIC')}
    nx.draw_networkx_edge_labels(G,pos,edge_labels=edge_labels,font_size=6,ax=ax,label_pos=.55)
    ax.set_title(title+' | edge labels show normalized weights / probabilities',fontsize=14,fontweight='bold'); ax.axis('off'); plt.tight_layout()
    return fig

def visualize_multi_course_graph(profile, course_features, comparison_results, student_name, student_country=None, student_university=None):
    cg=generate_comparative_cognitive_graph(student_name,profile,list(course_features),course_features,comparison_results, max(course_features,key=lambda c:comparison_results.get(c,{}).get('predicted_grade',0)))
    return visualize_comparative_cognitive_graph(cg,profile,comparison_results,title='Multi-Course Cognitive Graph')

def persist_hybrid_graph_neo4j(student_profile,cg,course_features,comparison_results,run_id=None):
    if GraphDatabase is None: return False,'Neo4j Python driver is not installed.'
    if not all([NEO4J_URI,NEO4J_USER,NEO4J_PASSWORD,NEO4J_DATABASE]): return False,'Neo4j is not configured. Add NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD and NEO4J_DATABASE to Streamlit Secrets or .env.'
    driver=None
    try:
        driver=GraphDatabase.driver(NEO4J_URI,auth=(NEO4J_USER,NEO4J_PASSWORD)); driver.verify_connectivity()
        sid=str(student_profile.get('student_id') or hashlib.sha256((str(student_profile.get('name'))+str(student_profile.get('email',''))).encode()).hexdigest()[:20])
        with driver.session(database=NEO4J_DATABASE) as session:
            session.run('MERGE (s:Student {student_id:$sid}) SET s.name=$name,s.country=$country,s.university=$university,s.visual=$visual,s.sensing=$sensing,s.active=$active,s.global=$global_score,s.updated_at=datetime()',sid=sid,name=student_profile.get('name','Student'),country=student_profile.get('country',''),university=student_profile.get('university',''),visual=student_profile.get('visual',.5),sensing=student_profile.get('sensing',.5),active=student_profile.get('active',.5),global_score=student_profile.get('global',.5))
            for pole,key in [('Visual','visual'),('Sensing','sensing'),('Active','active'),('Global','global')]:
                session.run('MERGE (d:CognitiveDimension {name:$pole}) WITH d MATCH (s:Student {student_id:$sid}) MERGE (s)-[r:HAS_COGNITIVE_PROFILE]->(d) SET r.score=$score',pole=pole,sid=sid,score=float(student_profile.get(key,.5)))
            for cname,feats in course_features.items():
                res=comparison_results.get(cname,{})
                session.run('MERGE (c:Course {name:$name}) SET c.C_vis=$cv,c.C_prac=$cp,c.C_struct=$cs,c.source_url=$url,c.updated_at=datetime()',name=cname,cv=float(feats.get('C_vis',.5)),cp=float(feats.get('C_prac',.5)),cs=float(feats.get('C_struct',.5)),url=feats.get('source_url',''))
                session.run('MATCH (s:Student {student_id:$sid}),(c:Course {name:$name}) MERGE (s)-[r:CONSIDERS]->(c) SET r.probability=$prob,r.ite=$ite,r.predicted_grade=$grade,r.recommended=$recommended',sid=sid,name=cname,prob=float(cg.course_probabilities.get(cname,0)),ite=float(res.get('ite',0)),grade=float(res.get('predicted_grade',0)),recommended=(cname==cg.best_course))
                for pole,key,feature in [('Visual','visual','C_vis'),('Sensing','sensing','C_prac'),('Active','active','C_prac'),('Global','global','C_struct')]:
                    session.run('MERGE (d:CognitiveDimension {name:$pole}) WITH d MATCH (c:Course {name:$course}) MERGE (d)-[r:ALIGNMENT_WITH]->(c) SET r.strength=$strength',pole=pole,course=cname,strength=float(student_profile.get(key,.5))*float(feats.get(feature,.5)))
                topics=feats.get('topics',[])
                for i,topic in enumerate(topics[:3]):
                    tname=f'{cname} :: {topic}'; att=float(next((cg.node_meta[n].get('attention_weight') for n in cg.V if n==tname),0))
                    session.run('MERGE (t:Topic {name:$name,course:$course}) SET t.relevance=$rel,t.attention_weight=$att WITH t MATCH (c:Course {name:$course}) MERGE (c)-[r:INCLUDES_TOPIC]->(t) SET r.attention_weight=$att',name=tname,course=cname,rel=[.8,.9,.85][i],att=att)
            session.run('MATCH (s:Student {student_id:$sid}) SET s.recommended_course=$best',sid=sid,best=cg.best_course)
        return True,'Hybrid learner-course-topic graph saved to Neo4j Aura.'
    except Exception as exc: return False,f'Neo4j save failed: {exc}'
    finally:
        if driver:
            try: driver.close()
            except Exception: pass

# ==========================================
# SECTION 8: CAUSAL AI / DML ANALYSIS
# ==========================================
REQUIRED_NUMERIC_COLS=['visual','sensing','active','global','prior_gpa','C_vis','C_prac','C_struct','final_grade']

def load_research_dataset(path=DATASET_PATH):
    if not os.path.exists(path): raise FileNotFoundError(f'Research dataset not found: {path}. Upload CogNet_Advisory_Data.csv to the repository.')
    df=pd.read_csv(path,on_bad_lines='skip',low_memory=False)
    aliases={'Visual':'visual','Sensing':'sensing','Active':'active','Global':'global','GPA':'prior_gpa','Prior_GPA':'prior_gpa','Final_Grade':'final_grade'}
    df.rename(columns=aliases,inplace=True)
    missing=[c for c in REQUIRED_NUMERIC_COLS if c not in df.columns]
    if missing: raise ValueError('Dataset missing columns: '+', '.join(missing))
    for c in REQUIRED_NUMERIC_COLS: df[c]=pd.to_numeric(df[c],errors='coerce')
    df=df.replace([np.inf,-np.inf],np.nan).dropna(subset=REQUIRED_NUMERIC_COLS)
    if len(df)<30: raise ValueError(f'Only {len(df)} complete rows remain; at least 30 are required for this exploratory DML routine.')
    return df

def get_comparative_analysis(profile,course_features,llm=None,student_country='Pakistan',student_university=None,dataset_path=DATASET_PATH):
    df=load_research_dataset(dataset_path)
    X=df[['visual','sensing','active','global']].to_numpy(float)
    W=df[['prior_gpa']].to_numpy(float)
    T=df[['C_vis','C_prac','C_struct']].to_numpy(float)
    Y=df['final_grade'].to_numpy(float)
    mean_t=T.mean(axis=0)
    dml=None; dml_status='EconML unavailable; reporting alignment-only estimates.'
    if ECONML_OK:
        try:
            dml=LinearDML(model_y=GradientBoostingRegressor(random_state=42),model_t=MultiOutputRegressor(GradientBoostingRegressor(random_state=43)),discrete_treatment=False,cv=3,random_state=42)
            dml.fit(Y,T,X=X,W=W)
            student_x=np.array([[profile['visual'],profile['sensing'],profile['active'],profile['global']]])
            dml_status='LinearDML fitted. Estimates remain exploratory; causal interpretation requires identification assumptions and diagnostics.'
        except Exception as exc:
            dml_status=f'LinearDML could not be fitted ({exc}); using non-causal alignment scores only.'
    results={}
    for cname,feats in course_features.items():
        t1=np.array([feats.get('C_vis',.5),feats.get('C_prac',.5),feats.get('C_struct',.5)],dtype=float)
        delta=t1-mean_t
        ite=float(np.asarray(dml.effect(student_x,T0=mean_t.reshape(1,-1),T1=t1.reshape(1,-1))).reshape(-1)[0]) if dml is not None else 0.0
        alignment=float((profile['visual']*t1[0]+profile['sensing']*t1[1]+profile['active']*t1[1]+profile['global']*t1[2])/4)
        base_grade=float(np.clip(df.final_grade.mean()+0.12*(alignment-.5),0,1))
        predicted=float(np.clip(base_grade+ite,0,1))
        src_type,src_label=detect_course_source(feats.get('source_url',''),student_country,student_university)
        results[cname]={'ite':ite,'predicted_grade':predicted,'base_grade':base_grade,'alignment_score':alignment,'C_vis':float(t1[0]),'C_prac':float(t1[1]),'C_struct':float(t1[2]),'source_type':src_type,'source_label':src_label,'matches':{},'causal_model_available':dml is not None,'treatment_delta':delta.tolist()}
    if not results: raise ValueError('No courses available for comparison.')
    # Select by combined normalized score; do not select solely by sign/noisy ITE.
    probabilities,scores=compute_course_scores(profile,course_features,results)
    best=max(probabilities,key=probabilities.get)
    for cname in results: results[cname]['course_probability']=probabilities[cname]; results[cname]['recommendation_score']=scores[cname]
    best_result=results[best]
    explanation=build_master_causal_explanation(profile,results,best,df,dml_status)
    return best,results,explanation,df,float(mean_t[0]),dml_status

def build_master_causal_explanation(profile,results,best_course,df,dml_status):
    r=results[best_course]
    dimensions=[('visual',profile['visual']),('sensing',profile['sensing']),('active',profile['active']),('global',profile['global'])]
    strongest=max(dimensions,key=lambda x:x[1])
    ordered=sorted(results.items(),key=lambda x:x[1]['course_probability'],reverse=True)
    ranking='; '.join(f"{n} ({d['course_probability']:.1%})" for n,d in ordered)
    causal_text=(f"The exploratory estimated treatment contrast is {r['ite']:+.4f} on the normalized outcome scale." if r['causal_model_available'] else 'No causal effect estimate was available; this recommendation is based on cognitive alignment and comparative scoring.')
    return (f"MASTER CAUSAL / COGNITIVE EXPLANATION\n\nRecommended course: {best_course}. Its normalized comparative recommendation probability is {r['course_probability']:.1%}. "
            f"The strongest measured FSLSM dimension in this profile is {strongest[0]} ({strongest[1]:.2f}). "
            f"The course alignment score is {r['alignment_score']:.3f}; its provisional predicted-grade index is {r['predicted_grade']:.3f}. {causal_text} "
            f"Course ranking: {ranking}.\n\nResearch data: n={len(df)}, mean final grade={df.final_grade.mean():.3f}. "
            f"Interpretation: {dml_status} Course probabilities are normalized ranking scores, not calibrated probabilities of passing or achieving a particular grade. Predicted-grade index is a model score, not an independently validated prediction.")

# ==========================================
# SECTION 9: PDF REPORT GENERATION
# ==========================================
def generate_pdf_report(profile,comparison_results,explanation,cg,simple_fig,student_name,country,degree,semester,university,courses,course_features,logo_path=None,avg_vis=0.5):
    buffer=BytesIO()
    with PdfPages(buffer) as pdf:
        fig,ax=plt.subplots(figsize=(8.27,11.69)); ax.axis('off')
        ax.text(.06,.96,'CogNet Advisor — Research Assessment Report',fontsize=17,fontweight='bold',va='top')
        meta=f'Student: {student_name}\nCountry: {country}\nDegree: {degree}\nAcademic year: {semester}\nUniversity: {university or "Not specified"}\nCourses compared: {", ".join(courses)}'
        ax.text(.06,.86,meta,fontsize=10,va='top',linespacing=1.6)
        ax.text(.06,.67,'FSLSM normalized profile',fontsize=12,fontweight='bold')
        y=.62
        for k in ['visual','sensing','active','global']:
            ax.text(.08,y,f'{k.title():12s} {profile[k]:.3f}',fontsize=10); y-=.035
        ax.text(.06,.43,'Course comparison',fontsize=12,fontweight='bold')
        y=.39
        for name,d in sorted(comparison_results.items(),key=lambda x:x[1]['course_probability'],reverse=True):
            ax.text(.08,y,f"{name}: probability={d['course_probability']:.1%}; alignment={d['alignment_score']:.3f}; ITE={d['ite']:+.4f}",fontsize=8); y-=.035
        ax.text(.06,.08,'Probabilities are comparative normalized scores. Causal estimates are exploratory and conditional on identification assumptions.',fontsize=8,wrap=True)
        pdf.savefig(fig,bbox_inches='tight'); plt.close(fig)
        if simple_fig is not None: pdf.savefig(simple_fig,bbox_inches='tight')
        fig,ax=plt.subplots(figsize=(8.27,11.69)); ax.axis('off'); ax.text(.05,.97,explanation,va='top',fontsize=9,wrap=True,linespacing=1.45); pdf.savefig(fig,bbox_inches='tight'); plt.close(fig)
    buffer.seek(0); return buffer

# ==========================================
# SECTION 10: STREAMLIT APPLICATION
# ==========================================
def main():
    st.set_page_config(page_title='CogNet Advisor',layout='wide')
    if not check_password(): st.stop()
    st.title('CogNet Advisor')
    st.markdown('*Cognitive Graph-Based Personalized Course Recommendation and Exploratory Causal AI Framework*')
    with st.sidebar:
        st.header('Model configuration')
        api_key=st.text_input('OpenAI API key (optional if configured in Secrets)',type='password',value='')
        llm,active_model=build_llm(api_key or None)
        st.caption(f'Active language model: {active_model}')
        st.header('Student profile')
        name=st.text_input('Student name','Student')
        country=st.selectbox('Country',['Pakistan','USA','UK','Canada','Australia','India','Other'])
        degree=st.selectbox('Degree',['BS Computer Science','BS Software Engineering','BS Data Science','Other'])
        semester=st.selectbox('Academic year',list(range(2020,2031)),index=6)
        university=st.text_input('University (optional)')
        st.header('Courses to compare')
        course1=st.text_input('Course 1','Artificial Intelligence')
        course2=st.text_input('Course 2','Computer Networks')
        course3=st.text_input('Course 3','Data Science')
        courses=list(dict.fromkeys([c.strip() for c in [course1,course2,course3] if c.strip()]))
        if st.button('Start / Reset Assessment',type='primary'):
            for key in ['profile','analysis_started','best_course','results','cg','explanation','pdf_buffer','course_features','neo4j_status']:
                st.session_state.pop(key,None)
            st.session_state.start_assessment=True
            st.rerun()
    # State defaults
    st.session_state.setdefault('start_assessment',False)
    if st.session_state.get('start_assessment') and 'profile' not in st.session_state:
        st.subheader('FSLSM Questionnaire')
        with st.form('fslsm_form'):
            answers=[]
            for idx,(qt,dim,pole) in enumerate(FSLSM_QUESTIONS):
                oa,ob=extract_options(qt)
                clean=re.sub(r'\s*\(a\)\s*.*?\s*\(b\)\s*.*','',qt).strip()
                choice=st.radio(f'Q{idx+1}: {clean}',[f'(a) {oa}',f'(b) {ob}'],key=f'fslsm_{idx}',index=None)
                answers.append(choice)
            submitted=st.form_submit_button('Submit questionnaire')
        if submitted:
            if any(a is None for a in answers): st.error('Please answer every questionnaire item.')
            else:
                agent=FSLSMAgent(llm)
                agent.answers=[(dim,1 if answers[i].startswith('(a)') == (pole=='a') else -1) for i,(_,dim,pole) in enumerate(FSLSM_QUESTIONS)]
                st.session_state.profile=agent.compute_profile(); st.success('FSLSM profile calculated.'); st.session_state.analysis_started=False
                st.rerun()
    if st.session_state.get('profile') is not None:
        st.subheader('Learner cognitive profile')
        profile=st.session_state.profile
        st.dataframe(pd.DataFrame([{'Dimension':k.title(),'Normalized score':profile[k]} for k in ['visual','sensing','active','global']]),use_container_width=True,hide_index=True)
        if st.button('Run CogNet analysis',type='primary'):
            if not courses: st.error('Enter at least one course in the sidebar.')
            else:
                with st.spinner('Discovering course sources, generating topics, running comparative and causal analysis...'):
                    try:
                        embeddings=None
                        if LANGCHAIN_OK and (api_key or load_api_key()):
                            try: embeddings=OpenAIEmbeddings(api_key=api_key or load_api_key())
                            except Exception: pass
                        rag=BackgroundRAGPreparer(llm,embeddings); features=rag.run(country,degree,courses,university)
                        best,results,explanation,df,avg_vis,dml_status=get_comparative_analysis(profile,features,llm,country,university)
                        cg=generate_comparative_cognitive_graph(name,profile,courses,features,results,best,country,degree,semester,university,llm=llm)
                        graph_fig=visualize_comparative_cognitive_graph(cg,profile,results)
                        student_profile={'name':name,'country':country,'university':university,'visual':profile['visual'],'sensing':profile['sensing'],'active':profile['active'],'global':profile['global']}
                        saved,msg=persist_hybrid_graph_neo4j(student_profile,cg,features,results)
                        pdf=generate_pdf_report(profile,results,explanation,cg,graph_fig,name,country,degree,semester,university,courses,features,LOGO_PATH,avg_vis)
                        st.session_state.update({'course_features':features,'results':results,'best_course':best,'explanation':explanation,'cg':cg,'graph_fig':graph_fig,'pdf_buffer':pdf,'neo4j_status':(saved,msg),'dml_status':dml_status,'research_n':len(df)})
                        st.rerun()
                    except Exception as exc: st.exception(exc)
    if st.session_state.get('best_course'):
        st.divider(); st.header('CogNet Advisor Results')
        st.success(f"Recommended course: {st.session_state.best_course}")
        tab1,tab2,tab3,tab4,tab5=st.tabs(['Hybrid cognitive graph','Course comparison','Causal AI & master explanation','International courses','Neo4j & report'])
        with tab1:
            st.pyplot(st.session_state.graph_fig,use_container_width=True)
            st.caption('Solid green edges mark the recommended course path. Topic attention weights are normalized within each course.')
            node_rows=[]
            for node in st.session_state.cg.V:
                meta=st.session_state.cg.node_meta[node]
                if meta.get('type')=='topic': node_rows.append({'Course':meta.get('course'),'Topic':node.split(' :: ',1)[-1],'Attention weight':meta.get('attention_weight',0),'Relevance':meta.get('relevance',0)})
            if node_rows: st.dataframe(pd.DataFrame(node_rows),use_container_width=True,hide_index=True)
        with tab2:
            rows=[]
            for c,d in st.session_state.results.items(): rows.append({'Course':c,'Recommendation probability':d['course_probability'],'Alignment':d['alignment_score'],'Predicted grade index':d['predicted_grade'],'Exploratory ITE':d['ite'],'Source type':d['source_label']})
            st.dataframe(pd.DataFrame(rows).sort_values('Recommendation probability',ascending=False),use_container_width=True,hide_index=True)
            st.bar_chart(pd.DataFrame(rows).set_index('Course')['Recommendation probability'])
        with tab3:
            st.subheader('Causal AI status'); st.info(st.session_state.dml_status)
            st.subheader('Master causal explanation'); st.write(st.session_state.explanation)
            st.warning('Causal interpretation requires consistency, positivity, conditional exchangeability, temporal ordering, correct treatment definition, and no important unmeasured confounding. Do not describe these exploratory estimates as established causal effects.')
        with tab4:
            st.subheader('International / foreign course recommendations')
            for course,feats in st.session_state.course_features.items():
                st.markdown(f'**{course}**')
                src_type,src_label=detect_course_source(feats.get('source_url',''),country,university)
                st.caption(f'Primary source classification: {src_label}')
                for item in feats.get('international_sources',[]):
                    st.markdown(f"- [{item.get('title','Course resource')}]({item.get('url','#')}) — {item.get('snippet','')}")
                st.markdown('Learning platforms: '+ ' | '.join(f"[{k}]({v[0][1]})" for k,v in get_learning_resources_with_urls(course).items()))
        with tab5:
            saved,msg=st.session_state.get('neo4j_status',(False,'Not attempted'))
            (st.success if saved else st.warning)(msg)
            st.code('MATCH (s:Student)-[r:CONSIDERS]->(c:Course) RETURN s,r,c',language='cypher')
            st.code('MATCH (c:Course)-[r:INCLUDES_TOPIC]->(t:Topic) RETURN c,r,t',language='cypher')
            if st.session_state.get('pdf_buffer'):
                st.download_button('Download complete PDF research report',data=st.session_state.pdf_buffer,file_name='CogNet_Advisor_Report.pdf',mime='application/pdf')

if __name__=='__main__':
    main()
