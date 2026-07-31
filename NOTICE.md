# Notice

Public Release 1.2.0 is a self-contained Python and Streamlit implementation of the scientific models cited in the application. It does not contain the source papers, complete supporting-information files, raw detector archives, or private validation snapshots.

## Scientific source boundary

The public interface uses eight numbered primary references, defined centrally in `workbench/references.py` and cross-referenced under **Methods & references**.

- Properties 1–48 cite their corresponding journal articles.
- Fish kinetics cites Deedar Nabi's 2014 Ph.D. thesis, Chapter 4 and Appendix III.
- Air–skin, air–fat, and air–lung cite Muhammad Irfan Khawar's 2026 Ph.D. thesis, Section 4.4.1 and Dataset VI.
- The air–tissue coefficients are independent full-precision refits to rounded thesis targets and are not presented as verbatim reported coefficients.
- The skin-permeability target basis is described through Naseem et al. (2021); no separate supporting skin-model publication is included in the public bibliography.

Model-derived target values, mixed experimental/model-derived datasets, validation limitations, and applicability cautions are disclosed in the interface and property registry. Estimates are for research screening and are not regulatory or clinical determinations.

## Software lineage

The MIT license preserves both the 2026 workbench copyright notice and the 2015 J. Samuel Arey and Deedar Nabi notice associated with the earlier software record. Scientific publications are cited for equations and evidence; citation does not alter software copyright ownership.
