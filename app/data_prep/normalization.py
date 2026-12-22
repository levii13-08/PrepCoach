"""Heuristics for shaping raw data into project schemas."""

from __future__ import annotations

import re
from collections import OrderedDict

from app.schemas.data_models import Difficulty, QuestionType, RoleCode, Seniority, Topic

_ROLE_PATTERNS: list[tuple[RoleCode, tuple[str, ...]]] = [
    (RoleCode.GENAI, ("genai", "generative ai", "llm", "prompt", "agentic")),
    (RoleCode.MLE, ("machine learning engineer", "ml engineer", "applied scientist", "mlops")),
    (RoleCode.AI, ("ai engineer", "artificial intelligence", "nlp engineer", "computer vision")),
    (RoleCode.DS, ("data scientist", "data science", "analytics", "research scientist")),
    (RoleCode.SWE, ("software engineer", "backend", "frontend", "full stack", "developer")),
]

_SENIORITY_PATTERNS: list[tuple[Seniority, tuple[str, ...]]] = [
    (Seniority.STAFF, ("staff", "principal", "architect", "lead")),
    (Seniority.SENIOR, ("senior", "sr.", "sr ", "sde 3", "iii")),
    (Seniority.MID, ("mid", "intermediate", "sde 2", "ii")),
    (Seniority.JUNIOR, ("junior", "entry", "graduate", "new grad", "intern", "trainee", "associate")),
]

_SKILL_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("Python", ("python",)),
    ("SQL", ("sql", "postgres", "mysql", "sqlite")),
    ("PyTorch", ("pytorch",)),
    ("TensorFlow", ("tensorflow",)),
    ("Scikit-learn", ("scikit", "sklearn")),
    ("Deep Learning", ("deep learning", "neural network", "cnn", "rnn")),
    ("Machine Learning", ("machine learning", "ml ")),
    ("MLOps", ("mlops", "feature store", "model monitoring", "airflow", "kubeflow")),
    ("RAG", ("rag", "retrieval augmented generation")),
    ("LangChain", ("langchain",)),
    ("LangGraph", ("langgraph",)),
    ("Vector Databases", ("vector database", "vector db", "pinecone", "weaviate", "chroma", "faiss")),
    ("Transformers", ("transformer", "hugging face", "bert", "gpt")),
    ("LLMs", ("llm", "large language model", "prompt engineering")),
    ("System Design", ("system design", "distributed system", "scalability", "microservices")),
    ("Data Structures", ("data structure", "algorithm", "leetcode", "binary tree", "graph")),
    ("OOP", ("object oriented", "oop", "class design")),
    ("JavaScript", ("javascript", "typescript", "react", "node.js", "nodejs")),
    ("Java", ("java", "spring")),
    ("Cloud", ("aws", "gcp", "azure", "cloud")),
    ("Docker", ("docker", "container")),
    ("Kubernetes", ("kubernetes", "k8s")),
]

_TOPIC_PATTERNS: list[tuple[Topic, tuple[str, ...]]] = [
    (Topic.RAG, ("rag", "retrieval augmented generation", "retrieval")),
    (Topic.AGENTS, ("langgraph", "agent", "tool calling", "planner")),
    (Topic.LLMS, ("llm", "transformer", "prompt", "gpt")),
    (Topic.MLOPS, ("mlops", "deployment", "monitoring", "pipeline")),
    (Topic.DEEP_LEARNING, ("deep learning", "cnn", "rnn", "neural")),
    (Topic.ML_THEORY, ("bias variance", "overfitting", "regularization", "cross validation")),
    (Topic.ML, ("machine learning", "model", "feature engineering")),
    (Topic.SYSTEM_DESIGN, ("system design", "scalable", "distributed", "architecture")),
    (Topic.DSA, ("algorithm", "data structure", "tree", "graph", "dynamic programming")),
    (Topic.OOP, ("class", "inheritance", "polymorphism", "object oriented")),
    (Topic.AI, ("artificial intelligence", "nlp", "computer vision")),
    (Topic.SWE, ("api", "backend", "frontend", "software", "testing")),
]


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def infer_role(title: str, body: str = "") -> RoleCode:
    normalized = _normalize_text(f"{title} {body}")
    for role, patterns in _ROLE_PATTERNS:
        if any(pattern in normalized for pattern in patterns):
            return role
    return RoleCode.SWE


def infer_seniority(title: str, body: str = "") -> Seniority | None:
    normalized = _normalize_text(f"{title} {body}")
    for seniority, patterns in _SENIORITY_PATTERNS:
        if any(pattern in normalized for pattern in patterns):
            return seniority
    return None


def extract_skills(text: str, *, limit: int = 10) -> list[str]:
    normalized = f" {_normalize_text(text)} "
    matches: list[str] = []
    for skill, patterns in _SKILL_PATTERNS:
        if any(f" {pattern} " in normalized or pattern in normalized for pattern in patterns):
            matches.append(skill)
    if not matches:
        matches = ["Problem Solving", "Communication"]
    return list(OrderedDict.fromkeys(matches))[:limit]


def infer_question_topic(question: str, answer: str = "", default: Topic = Topic.SWE) -> Topic:
    normalized = _normalize_text(f"{question} {answer}")
    for topic, patterns in _TOPIC_PATTERNS:
        if any(pattern in normalized for pattern in patterns):
            return topic
    return default


def infer_question_type(question: str, topic: Topic) -> QuestionType:
    normalized = _normalize_text(question)
    if topic == Topic.SYSTEM_DESIGN:
        return QuestionType.SYSTEM_DESIGN
    if topic in {Topic.DSA, Topic.OOP} or any(word in normalized for word in ("implement", "code", "write a function")):
        return QuestionType.CODING
    if topic in {Topic.ML, Topic.ML_THEORY, Topic.DEEP_LEARNING, Topic.MLOPS, Topic.AI, Topic.LLMS, Topic.RAG, Topic.AGENTS}:
        return QuestionType.ML
    if any(word in normalized for word in ("behavior", "conflict", "team", "stakeholder")):
        return QuestionType.BEHAVIORAL
    return QuestionType.SWE


def infer_question_difficulty(question: str, answer: str = "") -> Difficulty:
    normalized = _normalize_text(f"{question} {answer}")
    if any(marker in normalized for marker in ("design", "tradeoff", "distributed", "optimize", "scale", "production")):
        return Difficulty.HARD
    if any(marker in normalized for marker in ("what is", "define", "difference between", "basic")):
        return Difficulty.EASY
    return Difficulty.MEDIUM


def infer_role_tags(question: str, answer: str = "", topic: Topic | None = None) -> list[RoleCode]:
    normalized = _normalize_text(f"{question} {answer}")
    tags: list[RoleCode] = []
    if topic in {Topic.ML, Topic.ML_THEORY, Topic.DEEP_LEARNING, Topic.MLOPS}:
        tags.extend([RoleCode.MLE, RoleCode.DS])
    if topic in {Topic.AI, Topic.LLMS, Topic.RAG, Topic.AGENTS}:
        tags.extend([RoleCode.AI, RoleCode.GENAI, RoleCode.MLE])
    if topic in {Topic.SWE, Topic.DSA, Topic.OOP, Topic.SYSTEM_DESIGN}:
        tags.append(RoleCode.SWE)
    if "data scientist" in normalized:
        tags.append(RoleCode.DS)
    if not tags:
        tags = [RoleCode.SWE]
    return list(OrderedDict.fromkeys(tags))


def build_expected_points(question: str, answer: str = "", *, limit: int = 4) -> list[str]:
    source = answer or question
    chunks = re.split(r"(?<=[.!?])\s+|\n+", source)
    points: list[str] = []
    for chunk in chunks:
        cleaned = re.sub(r"\s+", " ", chunk).strip(" -•\t")
        if len(cleaned) < 18:
            continue
        points.append(cleaned.rstrip("."))
        if len(points) >= limit:
            break
    if not points:
        points = [
            "Explain the core concept clearly",
            "Cover tradeoffs and practical constraints",
            "Use a concrete example or implementation detail",
        ]
    return points[:limit]
