# Quantitative Pharmacology and Systems Biology Models

This repository provides the reference Python and MATLAB implementations for the quantitative systems pharmacology (QSP) model of follicular reserve and delayed repigmentation in vitiligo (Abbaspourasadollah, Z. and Tavassoly, I.).

The model consists of two coupled layers and a quantitative bridge:
- **Mechanistic layer:** 24-state network with 114 parameters.
- **Clinical layer:** Reduced response model with 8 parameters.
- **Bridge & Analysis:** Mapping between follicular reserve density and clinical repigmentation rates, aggregate data, parameter estimation routines, virtual population simulations, and stability analysis of untreated lesions.

## Repository Structure

```text
.
├── python/
│   └── qsp_vitiligo.py    # Reference Python implementation
├── matlab/
│   └── qsp_vitiligo.m     # Reference MATLAB implementation
├── CITATION.cff           # Citation metadata
├── LICENSE                # MIT License
└── README.md              # Repository documentation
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

## How to Run

### Python
To print the reference model outputs and numbers:
```bash
python python/qsp_vitiligo.py
```

To generate and save Figures 2–6 into `./figures`:
```bash
python python/qsp_vitiligo.py figures
```

### MATLAB
1. Open MATLAB and navigate to the `matlab/` directory (or add it to your MATLAB path).
2. Run the script:
```matlab
run('matlab/qsp_vitiligo.m')
```

## Citation

If you use this code in your research, please cite it using the metadata in `CITATION.cff` or GitHub's "Cite this repository" feature.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
