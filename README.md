# Coverage-dependent ascertainment of transcriptome-inferred mtDNA deletions in Parkinson's disease

Analysis code accompanying a Brief Communication submitted to the *Journal of Human Genetics*.

## Repository contents

- `code/01_analysis.py`: Primary statistical analyses of mitochondrial deletion calls and sequencing depth.
- `code/02_thinning_repeats.py`: Repeated breakpoint-support count-thinning analysis using hypergeometric resampling of existing FDR-significant calls.
- `code/03_figures.py`: Generation of Figures 1 and 2 (300-dpi PNG and PDF).
- `requirements.txt`: Python package dependencies and version specifications.
- `CITATION.cff`: Citation metadata.
- `LICENSE`: Repository license.

## Data availability

The source single-nucleus RNA-sequencing dataset is publicly available through the Gene Expression Omnibus (GEO) under accession number GSE243639. The published MitoDelta deletion-call output was reanalysed in this study. Derived data supporting the analyses will be archived separately in Zenodo. The Zenodo DOI will be added following deposition.

## Software

The analyses were performed using Python 3.14.7. Required package versions are listed in `requirements.txt`.

## Reproducibility

The analysis scripts require the derived input files that will be archived separately in Zenodo. Instructions for obtaining these files and running the scripts will be provided following data deposition.

The count-thinning procedure uses hypergeometric resampling of breakpoint-supporting and wild-type reads for existing FDR-significant calls. A call is retained when at least two deletion-supporting reads remain, consistent with the MitoDelta detection threshold. This procedure assesses coverage sensitivity among previously detected calls; it does not rerun MitoDelta, reprocess raw sequencing reads, or identify previously undetected deletion candidates.

## Scope of the analysis

This repository contains the statistical analysis and figure-generation scripts for the study. The study reanalyses published MitoDelta output and does not involve new variant calling from raw sequencing data.
