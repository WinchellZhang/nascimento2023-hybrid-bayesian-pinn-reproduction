# Data and Upstream Resources

Large files are not stored in this Git repository.

## NASA Randomized Battery Usage Dataset

- NASA Open Data catalog: https://data.nasa.gov/dataset/?organization=nasa&tags=batteries
- Consolidated open dataset record: https://zenodo.org/records/15277374
- Local archive used by this reproduction: `data/raw/NASA_Randomized_Battery_Usage.zip`

The reproduction uses the first three Uniform Distribution subsets from the
Randomized Battery Usage series:

1. Uniform Distribution Charge/Discharge
2. Uniform Distribution Discharge at Room Temperature
3. Uniform Distribution Variable Charge at Room Temperature

Download the dataset from the official/open record and extract the required
subsets under `external/data/`.

## Upstream Source

- NASA repository: https://github.com/nasa/Li-ion-Battery-Prognosis-Based-on-Hybrid-Bayesian-PINN

The required upstream source is vendored under
`external/NASA_Hybrid_Bayesian_PINN/` with local modern TensorFlow/Keras
compatibility changes. Dataset and generated training folders are excluded.

## Paper

- Paper DOI: https://doi.org/10.1038/s41598-023-33018-0
- Open-access article: https://www.nature.com/articles/s41598-023-33018-0
