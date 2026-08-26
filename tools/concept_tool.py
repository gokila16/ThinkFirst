"""
ThinkFirst concept decomposition tool.

Breaks a learning topic into an ordered progression of 3-5 concepts
that move from foundational knowledge toward application and synthesis.
"""

import json

from ibm_watsonx_orchestrate.agent_builder.tools import tool

# Curated decompositions for common topics
_TOPIC_MAP: dict[str, list[str]] = {
    "machine learning": [
        "what data and labels are",
        "how a model learns from examples",
        "bias-variance tradeoff",
        "evaluation and generalisation",
        "applying ML to real-world problems",
    ],
    "neural networks": [
        "what a neuron computes",
        "how layers compose representations",
        "backpropagation and gradient descent",
        "overfitting and regularisation",
        "designing architectures for tasks",
    ],
    "recursion": [
        "what a base case is",
        "how a function calls itself",
        "tracing a recursive call stack",
        "recursion vs iteration tradeoffs",
        "designing recursive algorithms",
    ],
    "photosynthesis": [
        "what inputs photosynthesis requires",
        "the light-dependent reactions",
        "the Calvin cycle",
        "why photosynthesis matters for life",
    ],
    "supply and demand": [
        "what demand means and its drivers",
        "what supply means and its drivers",
        "how equilibrium price is reached",
        "shifts in supply or demand curves",
        "applying supply-demand to real markets",
    ],
    "sorting algorithms": [
        "why sorting order matters",
        "bubble sort step by step",
        "merge sort and divide-and-conquer",
        "time and space complexity",
        "choosing the right sort for a problem",
    ],
    "natural selection": [
        "what heritable variation is",
        "how differential reproduction works",
        "what fitness means in context",
        "how traits change across generations",
        "applying natural selection to examples",
    ],
    "thermodynamics": [
        "what temperature and heat are",
        "the first law: energy conservation",
        "the second law: entropy",
        "heat engines and efficiency",
        "applying thermodynamics to systems",
    ],
    "probability": [
        "what a sample space is",
        "how to calculate basic probability",
        "conditional probability and independence",
        "Bayes theorem",
        "applying probability to real decisions",
    ],
    "electric circuits": [
        "what voltage current and resistance are",
        "Ohm's law",
        "series and parallel circuits",
        "power and energy in circuits",
        "designing a simple circuit",
    ],
    "the water cycle": [
        "evaporation and transpiration",
        "condensation and cloud formation",
        "precipitation and runoff",
        "groundwater and the water table",
    ],
    "blockchain": [
        "what a cryptographic hash is",
        "how blocks link into a chain",
        "consensus mechanisms",
        "what decentralisation means",
        "applying blockchain to use cases",
    ],
    "climate change": [
        "the greenhouse effect",
        "sources of anthropogenic emissions",
        "feedback loops in the climate system",
        "impacts on ecosystems and societies",
        "mitigation and adaptation strategies",
    ],
    "object oriented programming": [
        "what objects and classes are",
        "encapsulation and data hiding",
        "inheritance and polymorphism",
        "composition over inheritance",
        "designing a class hierarchy",
    ],
    "the scientific method": [
        "observation and question formation",
        "hypothesis and prediction",
        "experimental design and controls",
        "analysing and interpreting results",
        "peer review and reproducibility",
    ],
}


def _normalise(topic: str) -> str:
    return topic.strip().lower()


@tool
def decompose_topic(topic: str, baseline_familiarity: str) -> str:
    """
    Decompose a learning topic into an ordered concept progression.

    Returns 3-5 concepts ordered from foundational to applied. For topics in
    the curated library a hand-crafted progression is returned. For all other
    topics a generic four-concept scaffold is generated from the topic name.

    The returned object is suitable for storing directly as concept_progression
    in the session state.

    Args:
        topic: The subject the learner wants to study (e.g. "machine learning").
        baseline_familiarity: Learner's self-reported familiarity level —
            "low", "medium", or "high". High familiarity skips introductory
            concepts by starting at index 1.

    Returns:
        JSON string with keys:
            concepts       — ordered list of concept strings
            current_index  — starting index (0 for low/medium, 1 for high)
            current_concept — concepts[current_index]
            status         — always "in_progress" on decomposition
    """
    key = _normalise(topic)

    # Try exact match, then partial match
    concepts = _TOPIC_MAP.get(key)
    if concepts is None:
        for stored_key, stored_concepts in _TOPIC_MAP.items():
            if stored_key in key or key in stored_key:
                concepts = stored_concepts
                break

    if concepts is None:
        concepts = [
            f"foundations of {topic}",
            f"how {topic} works",
            f"why {topic} matters",
            f"applying {topic}",
        ]

    # High familiarity learners start one step ahead (skip pure definition)
    start_index = 1 if baseline_familiarity == "high" and len(concepts) > 1 else 0

    progression = {
        "concepts": concepts,
        "current_index": start_index,
        "current_concept": concepts[start_index],
        "status": "in_progress",
    }
    return json.dumps(progression)
