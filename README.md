# Quantitative Pharmacology and Systems Biology Models

This repository provides the reference Python and MATLAB implementations of a multi-scale Quantitative Systems Pharmacology (QSP) model for vitiligo. The codebase integrates:


- **Mechanistic layer:** 24-state network with 114 parameters.
- **Clinical layer:** Reduced response model with 8 parameters.
- **Bridge & Analysis:** Mapping between follicular reserve density and clinical repigmentation rates, aggregate data, parameter estimation routines, virtual population simulations, and stability analysis of untreated lesions.

## Repository Structure

```text
.
├── python/
│   └── qsp_vitiligo.py  # Reference Python implementation
├── matlab/
│   └── qsp_vitiligo.m   # Reference MATLAB implementation
└── README.md            # Repository documentation
```

## Software Requirements

### Python
- Python 3.8+
- `numpy`
- `scipy`
- `matplotlib` (required only for generating figures)

Install Python dependencies with:
```bash
pip install numpy scipy matplotlib
```

### MATLAB
- MATLAB (R2020b or later recommended) with standard ODE/optimization toolboxes.

## Running the Code

### Python
```bash
python python/qsp_vitiligo.py
```

### MATLAB
Open MATLAB in the repository root and run:
```matlab
qsp_vitiligo
```

## Citation

If you use this model in your research, please cite:

> Abbaspourasadollah, Z. et al. *Multi-Scale Quantitative Systems Pharmacology Model for Vitiligo.* (2025).
