"""Stable metadata for the Nabi et al. (2014) reference model."""

from __future__ import annotations

from dataclasses import asdict, dataclass


MODEL_ID = "nabi-2014-gcxgc-11-property"
MODEL_VERSION = "2014-reference.1"
DOI = "10.1021/es501674p"
CITATION = (
    "Nabi, D.; Gros, J.; Dimitriou-Christidis, P.; Arey, J. S. "
    "Mapping Environmental Partitioning Properties of Nonpolar Complex "
    "Mixtures by Use of GC×GC. Environ. Sci. Technol. 2014, 48 (12), 6814–6826. "
    "https://doi.org/10.1021/es501674p"
)
APPLICABILITY_DOMAIN = (
    "The 2014 model was developed for nonpolar organic chemicals.",
    (
        "It should not be presented as validated for chemicals with substantial "
        "localized hydrogen-bond donor or acceptor interactions."
    ),
    (
        "Predictions outside the alkane/calibration retention region are "
        "extrapolations and require additional scrutiny."
    ),
)


@dataclass(frozen=True)
class PropertyDefinition:
    """Machine-readable identity and display metadata for one output."""

    key: str
    paper_label: str
    quantity: str
    unit: str


PROPERTY_DEFINITIONS = (
    PropertyDefinition(
        "log_p_l",
        "log pL (Pa)",
        "liquid-state vapor pressure",
        "log10(Pa)",
    ),
    PropertyDefinition(
        "delta_h_vap",
        "delta Hvap (kJ/mol)",
        "enthalpy of vaporization",
        "kJ/mol",
    ),
    PropertyDefinition(
        "log_k_h_a",
        "log Kh-a",
        "hexadecane-air partition coefficient",
        "log10(dimensionless)",
    ),
    PropertyDefinition(
        "log_k_o_a",
        "log Ko-a",
        "octanol-air partition coefficient",
        "log10(dimensionless)",
    ),
    PropertyDefinition(
        "log_k_oc_a",
        "log KOC-a",
        "organic-carbon-air partition coefficient",
        "log10(L/kg)",
    ),
    PropertyDefinition(
        "log_k_a_w",
        "log Ka-w",
        "air-water partition coefficient",
        "log10(dimensionless)",
    ),
    PropertyDefinition(
        "log_s_w_l",
        "log SwL (mol/m3)",
        "subcooled-liquid water solubility",
        "log10(mol/m3)",
    ),
    PropertyDefinition(
        "log_k_o_w",
        "log Ko-w",
        "octanol-water partition coefficient",
        "log10(dimensionless)",
    ),
    PropertyDefinition(
        "log_k_oc_w",
        "log KOC-w",
        "organic-carbon-water partition coefficient",
        "log10(L/kg)",
    ),
    PropertyDefinition(
        "log_k_doc_w",
        "log KDOC-w",
        "dissolved-organic-carbon-water partition coefficient",
        "log10(L/kg)",
    ),
    PropertyDefinition(
        "log_bcf",
        "log BCF",
        "bioconcentration factor",
        "log10(L/kg)",
    ),
)

PROPERTY_KEYS = tuple(item.key for item in PROPERTY_DEFINITIONS)
PROPERTY_NAMES = tuple(item.paper_label for item in PROPERTY_DEFINITIONS)


def model_metadata() -> dict[str, object]:
    """Return JSON-ready metadata for user interfaces and APIs."""

    return {
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "paper_doi": DOI,
        "citation": CITATION,
        "property_count": len(PROPERTY_DEFINITIONS),
        "properties": [asdict(item) for item in PROPERTY_DEFINITIONS],
        "applicability_domain": list(APPLICABILITY_DOMAIN),
        "scientific_status": "verified reference implementation",
        "licensing_status": (
            "This Python package is available under the MIT License; "
            "model sources and data provenance are documented per endpoint."
        ),
    }
