# Dose point kernels

Source: Graves SA, Flynn RT, Hyer DE. *Dose point kernels for 2,174 radionuclides.* Med Phys. 2019;46(11):5284-5293.
doi:[10.1002/mp.13789](https://doi.org/10.1002/mp.13789) (open access: PMC7685392).

Licence: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
The files are unchanged copies of the published data. Taranis sums the electron emission files of a radionuclide,
truncates the kernel at 11 mm, samples it on the image voxel grid and normalises it to 1 (see
`TaranisLib/dosekernel.py`); the authors do not endorse Taranis.

| File | Radionuclide | Emission | Energy per decay |
|---|---|---|---|
| `90Y_64.10H_beta.io_processed.csv` | Y-90 | beta | 0.934 MeV |
| `166HO_26.80H_beta.io_processed.csv` | Ho-166 (26.8 h) | beta | 0.665 MeV |
| `166HO_26.824H_electron.io_processed.csv` | Ho-166 (26.8 h) | internal conversion and Auger electrons | 0.029 MeV |

Photon files are not used: their energy (Ho-166 about 4 %) is mostly deposited centimetres away, not locally.
To add a radionuclide, put its electron files here and add it to `NUCLIDES` in `TaranisLib/dosekernel.py`.
