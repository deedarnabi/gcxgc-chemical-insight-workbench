# GC×GC Chemical Insight Workbench

**Version 1.3.1**
Created and maintained by **Deedar Nabi**.

[Open the GC×GC Chemical Insight Workbench](https://gcxgc-chemical-insight-workbench.streamlit.app/)

Version 1.3.1 updates the cuticle–air equation using the study calibration. The 79 targets combine 16 literature values and 63 estimates from a recalibrated Abraham model. The cuticle–water equation, instrument calibration, and the 51 other properties are unchanged. The two cuticle models remain research previews. The [1.3.0 release](https://doi.org/10.5281/zenodo.25463056) preserves the earlier calibration.

The GC×GC Chemical Insight Workbench is an open-source research application for estimating and exploring physicochemical, environmental, biological, and screening-level effect properties of neutral, mainly nonpolar chemicals from comprehensive two-dimensional gas-chromatography retention information.

## What the workbench provides

- 53 direct property models organized into four scientific domains;
- published reference Programs A, B, and C;
- an advanced instrument-transfer workflow that fits α₁, α₂, and α₃ from user calibration data;
- actual named analytes and retention times reported in the source study;
- GC×GC peak maps and optional detector-intensity chromatograms;
- property contours, analyte tables, scientific comparisons, and downloadable results;
- biological-system visualizations and a separate fish-kinetics scenario; and
- nine scientific sources, including the unpublished cuticle study.

## Plant cuticle example

1. In **New analysis**, choose **Cuticle study · Program A** and **Calculate 53 properties**. This option uses the 50 named nonpolar analytes already included with the software.
2. Open **Property explorer**. Under **Guided properties → Biological**, choose **log Kcw** (cuticle/water) or **log Kca** (cuticle/air). Hover over a peak for its model estimate. A contour describes retention space, so it cannot establish peak purity or chemical identity.
3. Use **Biological systems → Plant cuticle** to compare and download both endpoints. **Tables & quality → Downloads** provides the full tables and calibration metadata. For naphthalene, the study example gives 3.3991 for log Kcw and 4.9492 for log Kca. The example verifies calculations. It includes calibration compounds.

Only the two cuticle properties use the study fit in this example. All 51 previous properties use their standard Program A coordinates. Exports label the cuticle coordinates `cuticle_u1` and `cuticle_u2`, the calibration `cuticle_calibration`, and the two predictions `log_Kcw_GCxGC` and `log_Kca_GCxGC`. The two property equations are fitted separately. All logarithms are base 10.

For other analyses, the cuticle equations use the selected reference program or custom instrument calibration. Apply them only to resolved, neutral, nonpolar constituents within a compatible, calibrated retention domain. Keep retention units consistent with the alkane and calibration tables. The paper example uses minutes in the first dimension and seconds in the second.

For uploads, the optional column `peak_status` accepts `resolved`, `unresolved`, `coeluting`, `polar`, `ionized` and `unknown`. Unresolved, coeluting, polar or ionized peaks, unrecognized labels, coincident times and first-dimension times outside the alkane ladder suppress cuticle estimates. Check `cuticle_status`. Missing or unknown status requires independent confirmation of peak resolution and chemical domain. The software cannot detect chemical polarity or chromatographic resolution from retention times alone.

The cuticle equations were fitted to 79 mixed targets each. The water equation used 19 literature values and 60 Abraham estimates. The air equation used 16 and 63, respectively. Their fit statistics describe reproduction of these targets. Neither model estimates rates of uptake, release or reaction. Stationary-phase candidates from the computational screening remain outside the measured-retention workflow.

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

Run `python -m unittest discover -s tests -v` from the package root with the dependencies installed. The tests cover the original and study calibrations, the direct equations, analyte and contour values, exports, applicability flags, the registry and a Streamlit walkthrough. The walkthrough uses Streamlit 1.61.1. The source for the coefficients and original calibration is recorded in `property_registry.json`. To refresh the cuticle rows of that registry and its Excel companion, run `python tools/refresh_cuticle_registry.py` from this package.

The direct models are intended primarily for neutral, nonpolar chemicals within the retention and calibration domains documented by their sources. Several endpoints use model-derived or mixed experimental/model-derived target values, as identified in the workbench. The air–tissue extensions are research-screening relationships pending independent experimental validation.

All estimates are intended for scientific research and screening. They are not regulatory, clinical, or experimental determinations.

To compare the 100 Program A predictions and both retention coordinates with the study calculations, run the following optional check using the extracted study archive.

```sh
python tests/verify_cuticle_archive.py /path/to/Cuticle_partitioning_data_and_code
```

## Primary scientific sources

1. Nabi, D.; Gros, J.; Dimitriou-Christidis, P.; Arey, J. S. Mapping Environmental Partitioning Properties of Nonpolar Complex Mixtures by Use of GC×GC. *Environ. Sci. Technol.* **2014**, *48* (12), 6814–6826. https://doi.org/10.1021/es501674p
2. Nabi, D.; Arey, J. S. Predicting Partitioning and Diffusion Properties of Nonpolar Chemicals in Biotic Media and Passive Sampler Phases by GC×GC. *Environ. Sci. Technol.* **2017**, *51* (5), 3001–3011. https://doi.org/10.1021/acs.est.6b05071
3. Naseem, S.; Zushi, Y.; Nabi, D. Development and Evaluation of Two-Parameter Linear Free Energy Models for the Prediction of Human Skin Permeability Coefficient of Neutral Organic Chemicals. *J. Cheminform.* **2021**, *13* (1), Article 25. https://doi.org/10.1186/s13321-021-00503-5
4. Aakash, A.; Kulsoom, R.; Khan, S.; Siddiqui, M. S.; Nabi, D. Novel Models for Accurate Estimation of Air–Blood Partitioning: Applications to Individual Compounds and Complex Mixtures of Neutral Organic Compounds. *J. Chem. Inf. Model.* **2023**, *63* (22), 7056–7066. https://doi.org/10.1021/acs.jcim.3c01288
5. Aakash, A.; Nabi, D. Reliable Prediction of Sensory Irritation Threshold Values of Organic Compounds Using New Models Based on Linear Free Energy Relationships and GC×GC Retention Parameters. *Chemosphere* **2023**, *313*, Article 137339. https://doi.org/10.1016/j.chemosphere.2022.137339
6. Khawar, M. I.; Arshad, M.; Achterberg, E. P.; Nabi, D. Streamlining Linear Free Energy Relationships of Proteins through Dimensionality Analysis and Linear Modeling. *J. Chem. Inf. Model.* **2024**, *64* (24), 9327–9340. https://doi.org/10.1021/acs.jcim.4c01289
7. Nabi, D. *Estimating Environmental Partitioning, Transport, and Uptake Properties for Nonpolar Chemicals Using GC×GC*. Ph.D. Thesis, École Polytechnique Fédérale de Lausanne, Lausanne, Switzerland, 2014; Thesis No. 6013. https://doi.org/10.5075/epfl-thesis-6013
8. Khawar, M. I. *Development of New Linear Free Energy Relationships for Estimation of Environmental Properties of Organic Chemicals*. Ph.D. Thesis, National University of Sciences & Technology, Islamabad, Pakistan, 2026.
9. Plant cuticle partitioning, study calibration. Unpublished research preview.

The **Methods & references** page in the workbench identifies the specific source associated with every model.

## Repository structure

- `app.py`: Streamlit entry point;
- `workbench/`: interface, calculations, plots, specialist models, data, and styles;
- `src/solmap_reference/`: scientific property-estimation package and frozen reference calibration data;
- `property_registry.json`: registry of the 53 direct property models; and
- `CITATION.cff`, `NOTICE.md`, and `LICENSE`: citation, scientific-source boundary, and software-licence information.

## Citation and licence

The [all-versions DOI](https://doi.org/10.5281/zenodo.21740507) identifies the continuing project. For reproducibility, cite the specific version used. The following citation belongs to the earlier release, which predates the cuticle models.

> Nabi, D. (2026). *GC×GC Chemical Insight Workbench* (Version 1.2.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.21740508

`CITATION.cff` provides the machine-readable citation. Please also cite the numbered primary source for each model used. The workbench is distributed under the MIT License. `LICENSE_OVERVIEW.md` explains the current copyright, preserved historical notice, and scientific-citation requirements.

Repository: https://github.com/deedarnabi/gcxgc-chemical-insight-workbench
