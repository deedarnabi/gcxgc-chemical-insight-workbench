"""Canonical primary references for the public workbench.

Every user-facing citation is generated from this module so that titles,
source types, numbering, links, and model locations remain consistent.
Supporting-information files inherit the number of their parent publication.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Reference:
    """One numbered primary source used by the workbench."""

    number: int
    key: str
    short_citation: str
    full_citation: str
    source_type: str
    model_location: str
    url: str = ""
    status_note: str = ""

    @property
    def label(self) -> str:
        return f"[{self.number}] {self.short_citation}"


REFERENCES = (
    Reference(
        1,
        "nabi_2014",
        "Nabi et al., 2014",
        (
            "Nabi, D.; Gros, J.; Dimitriou-Christidis, P.; Arey, J. S. "
            "Mapping Environmental Partitioning Properties of Nonpolar "
            "Complex Mixtures by Use of GC×GC. Environ. Sci. Technol. "
            "2014, 48 (12), 6814–6826. https://doi.org/10.1021/es501674p"
        ),
        "Journal article",
        (
            "Equations 5–7 and Supporting Information: GC×GC coordinate "
            "calibration, Programs A–C, named analytes, and properties 1–11."
        ),
        "https://doi.org/10.1021/es501674p",
    ),
    Reference(
        2,
        "nabi_arey_2017",
        "Nabi and Arey, 2017",
        (
            "Nabi, D.; Arey, J. S. Predicting Partitioning and Diffusion "
            "Properties of Nonpolar Chemicals in Biotic Media and Passive "
            "Sampler Phases by GC×GC. Environ. Sci. Technol. 2017, 51 (5), 3001–3011. https://doi.org/10.1021/acs.est.6b05071"
        ),
        "Journal article",
        (
            "Main article and Supporting Information: 26 additional "
            "partitioning, sampling, diffusion, uptake, and toxicity models."
        ),
        "https://doi.org/10.1021/acs.est.6b05071",
    ),
    Reference(
        3,
        "naseem_2021",
        "Naseem et al., 2021",
        (
            "Naseem, S.; Zushi, Y.; Nabi, D. Development and Evaluation of "
            "Two-Parameter Linear Free Energy Models for the Prediction of "
            "Human Skin Permeability Coefficient of Neutral Organic "
            "Chemicals. J. Cheminform. 2021, 13 (1), Article 25. https://doi.org/10.1186/s13321-021-00503-5"
        ),
        "Journal article",
        "Equation 7 and Supporting Information: human skin permeability model.",
        "https://doi.org/10.1186/s13321-021-00503-5",
    ),
    Reference(
        4,
        "aakash_2023_air_blood",
        "Aakash et al., 2023",
        (
            "Aakash, A.; Kulsoom, R.; Khan, S.; Siddiqui, M. S.; Nabi, D. "
            "Novel Models for Accurate Estimation of Air–Blood Partitioning: "
            "Applications to Individual Compounds and Complex Mixtures of "
            "Neutral Organic Compounds. J. Chem. Inf. Model. 2023, 63 (22), 7056–7066. https://doi.org/10.1021/acs.jcim.3c01288"
        ),
        "Journal article",
        "Equation 4 and Supporting Information: blood-to-air partition model.",
        "https://doi.org/10.1021/acs.jcim.3c01288",
    ),
    Reference(
        5,
        "aakash_nabi_2023_sensory",
        "Aakash and Nabi, 2023",
        (
            "Aakash, A.; Nabi, D. Reliable Prediction of Sensory Irritation "
            "Threshold Values of Organic Compounds Using New Models Based on "
            "Linear Free Energy Relationships and GC×GC Retention Parameters. "
            "Chemosphere 2023, 313, Article 137339. https://doi.org/10.1016/j.chemosphere.2022.137339"
        ),
        "Journal article",
        (
            "Main article and Supporting Information: nine sensory, "
            "irritation, respiratory, and neuroactivity endpoint models."
        ),
        "https://doi.org/10.1016/j.chemosphere.2022.137339",
    ),
    Reference(
        6,
        "khawar_2024_protein",
        "Khawar et al., 2024",
        (
            "Khawar, M. I.; Arshad, M.; Achterberg, E. P.; Nabi, D. "
            "Streamlining Linear Free Energy Relationships of Proteins "
            "through Dimensionality Analysis and Linear Modeling. J. Chem. "
            "Inf. Model. 2024, 64 (24), 9327–9340. https://doi.org/10.1021/acs.jcim.4c01289"
        ),
        "Journal article",
        (
            "Protein–water relationships used in the optional chained "
            "biological-system comparison."
        ),
        "https://doi.org/10.1021/acs.jcim.4c01289",
    ),
    Reference(
        7,
        "nabi_thesis_2014",
        "Nabi, 2014",
        (
            "Nabi, D. Estimating Environmental Partitioning, Transport, and "
            "Uptake Properties for Nonpolar Chemicals Using GC×GC. Ph.D. "
            "Thesis, École Polytechnique Fédérale de Lausanne, Lausanne, "
            "Switzerland, 2014; Thesis No. 6013. https://doi.org/10.5075/epfl-thesis-6013"
        ),
        "Ph.D. thesis",
        (
            "Chapter 4, Equation 4.8, and Appendix III: fish "
            "bioconcentration/depuration kinetics and supporting data."
        ),
        "https://doi.org/10.5075/epfl-thesis-6013",
    ),
    Reference(
        8,
        "khawar_thesis_2026",
        "Khawar, 2026",
        (
            "Khawar, M. I. Development of New Linear Free Energy "
            "Relationships for Estimation of Environmental Properties of "
            "Organic Chemicals. Ph.D. Thesis, National University of "
            "Sciences & Technology, Islamabad, Pakistan, 2026."
        ),
        "Ph.D. thesis",
        (
            "Section 4.4.1 and Dataset VI: air–skin, air–fat, and air–lung "
            "GC×GC models."
        ),
        status_note=(
            "Citation should be updated with the final repository URL or "
            "identifier after the thesis is formally deposited."
        ),
    ),
    Reference(
        9,
        "cuticle_study",
        "Aakash et al., manuscript",
        (
            "Aakash, A., Sharafat, Y. and Nabi, D. From molecules to mixtures: "
            "estimating plant cuticle–water and cuticle–air partitioning. "
            "Manuscript in preparation."
        ),
        "Unpublished manuscript",
        "Direct GC×GC models for log Kcw and log Kca and study-specific Program A calibration.",
        status_note="Unpublished study. The coefficients were checked against the study's calculation files.",
    ),
)

REFERENCE_BY_KEY = {reference.key: reference for reference in REFERENCES}


def reference_for_property(property_key: str, publication_year: int | None) -> Reference:
    """Return the primary workbench reference for one direct property model."""

    if property_key in {"log_Kcw_GCxGC", "log_Kca_GCxGC"}:
        return REFERENCE_BY_KEY["cuticle_study"]
    if property_key in {
        "log_k_sc_air_research",
        "log_k_fat_air_research",
        "log_k_lung_air_research",
    }:
        return REFERENCE_BY_KEY["khawar_thesis_2026"]
    if property_key.startswith("log_inverse_") or property_key == "log_draize_ratio":
        return REFERENCE_BY_KEY["aakash_nabi_2023_sensory"]
    if publication_year == 2014:
        return REFERENCE_BY_KEY["nabi_2014"]
    if publication_year == 2017:
        return REFERENCE_BY_KEY["nabi_arey_2017"]
    if publication_year == 2021:
        return REFERENCE_BY_KEY["naseem_2021"]
    if publication_year == 2023:
        return REFERENCE_BY_KEY["aakash_2023_air_blood"]
    raise KeyError(f"No primary reference is registered for {property_key!r}")


__all__ = (
    "REFERENCE_BY_KEY",
    "REFERENCES",
    "Reference",
    "reference_for_property",
)
