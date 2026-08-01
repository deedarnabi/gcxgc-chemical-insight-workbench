# GC×GC Chemical Insight Workbench

**Version 1.2.0**
Created and maintained by **Deedar Nabi**.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21740507.svg)](https://doi.org/10.5281/zenodo.21740507)

[Open the live GC×GC Chemical Insight Workbench](https://gcxgc-chemical-insight-workbench.streamlit.app/)

The GC×GC Chemical Insight Workbench is an open-source research application for estimating and exploring physicochemical, environmental, biological, and screening-level effect properties of neutral, mainly nonpolar chemicals from comprehensive two-dimensional gas-chromatography retention information.

## What the workbench provides

- 51 direct property models organized into four scientific domains;
- published reference Programs A, B, and C;
- an advanced instrument-transfer workflow that fits α₁, α₂, and α₃ from user calibration data;
- actual named analytes and retention times reported in the source study;
- GC×GC peak maps and optional detector-intensity chromatograms;
- property contours, analyte tables, scientific comparisons, and downloadable results;
- biological-system visualizations and a separate fish-kinetics scenario; and
- a consistent eight-reference bibliography with model-level cross-referencing.

## Run the workbench locally

### Windows

1. Download or clone this repository.
2. Double-click `START_WORKBENCH.bat`.
3. On the first run, the launcher creates a local `.venv` environment and installs the packages in `requirements.txt`.
4. Keep the terminal window open while using the workbench.
5. Open `http://localhost:8518` if the browser does not open automatically.

### Command line

Create and activate a Python 3.12 virtual environment, then run:

```text
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.port 8518
```

## Choose an instrument-calibration route

### Published reference programs

Programs A–C reproduce the published calibrations from Nabi et al. (2014). Choose the program corresponding to the published method, then use the named paper analytes or upload a table containing `name`, `t1`, and `t2`.

### Calibrate a compatible instrument method

Select **Advanced: calibrate my instrument** when using a compatible but modified temperature program, carrier-gas flow, or related instrument setting. The workflow requires:

- an n-alkane table with `carbon_number`, `t1`, and `t2`;
- a calibration-chemical table with `t1`, `t2`, and the Abraham descriptors `A`, `B`, `S`, `E`, `V`, and `L`;
- an analyte table with `name`, `t1`, and `t2`; and
- confirmation that the stationary-phase classes are 100% methylpolysiloxane in the first dimension and 50% phenyl methylpolysiloxane in the second dimension, or scientifically demonstrated equivalents.

The workflow fits α₁ and α₂ in equation 6 and α₃ in equation 7 of Nabi et al. (2014). Temperature program, carrier gas, and flow are recorded as method metadata; their chromatographic effects enter through the newly measured retention times rather than as direct equation inputs. The orthogonalization coefficient remains fixed at 1.1353.

The quality workspace reports fitted parameters, u₁/u₂ RMSE and R², retention-range coverage, extrapolation counts, and comparisons with Programs A–C. The 2014 study used 50 calibration chemicals, and its published program files contain 29–32 n-alkanes. These are comparison benchmarks rather than universal acceptance limits. Independent standards or holdout chemicals should be used to validate a transferred method.

Changing the stationary-phase chemistry or replacing the n-alkane homologous series requires a broader scientific rederivation and is outside this calibration route.

## Explore and export results

After completing an analysis, open **Property explorer** to examine:

- calculated values for all supplied analytes;
- the GC×GC chromatogram or peak map;
- selectable property-contour plots;
- environmental-behaviour classifications;
- biological partitioning and uptake views;
- calibration and applicability diagnostics; and
- wide results, readable results, and model metadata downloads.

## Validation and scientific limitations

Automated release checks cover the published Programs A–C, 50 named analytes per program, 48 core property outputs, the three air–tissue research extensions, equation-level calculations, custom-calibration parity, user-interface rendering, references, licensing, and package structure.

The direct models are intended primarily for neutral, nonpolar chemicals within the retention and calibration domains documented by their sources. Several endpoints use model-derived or mixed experimental/model-derived target values, as identified in the workbench. The air–tissue extensions are research-screening relationships pending independent experimental validation.

All estimates are intended for scientific research and screening. They are not regulatory, clinical, or experimental determinations.

## Primary scientific sources

1. Nabi, D.; Gros, J.; Dimitriou-Christidis, P.; Arey, J. S. Mapping Environmental Partitioning Properties of Nonpolar Complex Mixtures by Use of GC×GC. *Environ. Sci. Technol.* **2014**, *48* (12), 6814–6826. https://doi.org/10.1021/es501674p
2. Nabi, D.; Arey, J. S. Predicting Partitioning and Diffusion Properties of Nonpolar Chemicals in Biotic Media and Passive Sampler Phases by GC×GC. *Environ. Sci. Technol.* **2017**, *51* (5), 3001–3011. https://doi.org/10.1021/acs.est.6b05071
3. Naseem, S.; Zushi, Y.; Nabi, D. Development and Evaluation of Two-Parameter Linear Free Energy Models for the Prediction of Human Skin Permeability Coefficient of Neutral Organic Chemicals. *J. Cheminform.* **2021**, *13* (1), Article 25. https://doi.org/10.1186/s13321-021-00503-5
4. Aakash, A.; Kulsoom, R.; Khan, S.; Siddiqui, M. S.; Nabi, D. Novel Models for Accurate Estimation of Air–Blood Partitioning: Applications to Individual Compounds and Complex Mixtures of Neutral Organic Compounds. *J. Chem. Inf. Model.* **2023**, *63* (22), 7056–7066. https://doi.org/10.1021/acs.jcim.3c01288
5. Aakash, A.; Nabi, D. Reliable Prediction of Sensory Irritation Threshold Values of Organic Compounds Using New Models Based on Linear Free Energy Relationships and GC×GC Retention Parameters. *Chemosphere* **2023**, *313*, Article 137339. https://doi.org/10.1016/j.chemosphere.2022.137339
6. Khawar, M. I.; Arshad, M.; Achterberg, E. P.; Nabi, D. Streamlining Linear Free Energy Relationships of Proteins through Dimensionality Analysis and Linear Modeling. *J. Chem. Inf. Model.* **2024**, *64* (24), 9327–9340. https://doi.org/10.1021/acs.jcim.4c01289
7. Nabi, D. *Estimating Environmental Partitioning, Transport, and Uptake Properties for Nonpolar Chemicals Using GC×GC*. Ph.D. Thesis, École Polytechnique Fédérale de Lausanne, Lausanne, Switzerland, 2014; Thesis No. 6013. https://doi.org/10.5075/epfl-thesis-6013
8. Khawar, M. I. *Development of New Linear Free Energy Relationships for Estimation of Environmental Properties of Organic Chemicals*. Ph.D. Thesis, National University of Sciences & Technology, Islamabad, Pakistan, 2026.

The **Methods & references** page in the workbench identifies the specific source associated with every model.

## Repository structure

- `app.py`: Streamlit entry point;
- `workbench/`: interface, calculations, plots, specialist models, data, and styles;
- `src/solmap_reference/`: scientific property-estimation package and frozen reference calibration data;
- `property_registry.json`: registry of the 51 direct property models; and
- `CITATION.cff`, `NOTICE.md`, and `LICENSE`: citation, scientific-source boundary, and software-licence information.

## Citation and licence

To cite the continuing software project, use the [all-versions DOI](https://doi.org/10.5281/zenodo.21740507). To identify the exact archived release used in a study, cite Version 1.2.0:

> Nabi, D. (2026). *GC×GC Chemical Insight Workbench* (Version 1.2.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.21740508

`CITATION.cff` provides the machine-readable citation. Please also cite the numbered primary source for each model used. The workbench is distributed under the MIT License. `LICENSE_OVERVIEW.md` explains the current copyright, preserved historical notice, and scientific-citation requirements.

Repository: https://github.com/deedarnabi/gcxgc-chemical-insight-workbench
