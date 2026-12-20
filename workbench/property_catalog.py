"""User-facing scientific taxonomy for the public property explorer."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class CategoryInfo:
    key: str
    label: str
    short_label: str
    question: str
    description: str
    accent: str


CATEGORIES = (
    CategoryInfo(
        "foundational",
        "Physicochemical & partitioning",
        "Physicochemical",
        "How does the chemical partition and volatilize?",
        (
            "Core thermodynamic, volatility and phase-partitioning properties "
            "that underpin later fate and biological interpretation."
        ),
        "blue",
    ),
    CategoryInfo(
        "environmental",
        "Environmental fate & sampling",
        "Fate & sampling",
        "How might it move, diffuse or be sampled?",
        (
            "Passive-sampler phases, aqueous effects, diffusion and exchange "
            "properties used in environmental measurement and fate analysis."
        ),
        "green",
    ),
    CategoryInfo(
        "biological",
        "Biological partitioning & uptake",
        "Biological",
        "Where might it distribute in biological systems?",
        (
            "Plant cuticles, biotic phases, blood, skin, proteins, lipids "
            "and the three air-to-tissue research extensions."
        ),
        "purple",
    ),
    CategoryInfo(
        "effects",
        "Toxicity, sensory & neuroactivity",
        "Effects",
        "What screening-level biological effects are modeled?",
        (
            "Baseline toxicity, human sensory thresholds and animal "
            "irritation, respiratory and neuroactivity endpoints."
        ),
        "orange",
    ),
)

CATEGORY_BY_KEY = OrderedDict((category.key, category) for category in CATEGORIES)
CATEGORY_ORDER = tuple(CATEGORY_BY_KEY)

_EFFECT_TERMS = (
    "toxicity",
    "sensory",
    "eye assay",
    "neuroactivity",
    "respiratory assay",
    "irritation",
    "anesthesia",
    "convulsant",
)
_BIOLOGICAL_TERMS = (
    "cuticle",
    "biotic",
    "biological",
    "bioaccumulation",
    "skin",
    "tissue",
    "blood",
    "protein",
    "lipid",
    "permeability",
)
_ENVIRONMENTAL_TERMS = (
    "passive sampler",
    "aqueous",
    "diffusion",
    "exchange kinetics",
    "environmental fate",
    "sampling",
)


def category_key_for_definition(definition: object) -> str:
    """Return one stable user-facing category for a model definition."""

    searchable = " ".join(
        str(getattr(definition, attribute, ""))
        for attribute in ("key", "paper_label", "quantity", "family")
    ).lower()
    if any(term in searchable for term in _EFFECT_TERMS):
        return "effects"
    if any(term in searchable for term in _BIOLOGICAL_TERMS):
        return "biological"
    if any(term in searchable for term in _ENVIRONMENTAL_TERMS):
        return "environmental"
    return "foundational"


def definitions_by_category(
    definitions: Iterable[object],
) -> OrderedDict[str, list[object]]:
    grouped = OrderedDict((key, []) for key in CATEGORY_ORDER)
    for definition in definitions:
        grouped[category_key_for_definition(definition)].append(definition)
    return grouped


def category_property_labels(
    definitions: Sequence[object],
) -> dict[str, str]:
    return {
        str(getattr(definition, "paper_label")): category_key_for_definition(
            definition
        )
        for definition in definitions
    }


def search_definitions(
    definitions: Sequence[object],
    query: str,
) -> list[object]:
    normalized = query.strip().lower()
    if not normalized:
        return list(definitions)
    return [
        definition
        for definition in definitions
        if normalized
        in " ".join(
            str(getattr(definition, attribute, ""))
            for attribute in (
                "paper_label",
                "quantity",
                "family",
                "unit",
            )
        ).lower()
    ]
