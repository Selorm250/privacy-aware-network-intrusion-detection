# Dataset acquisition

The original data are not distributed here. Obtain the official CSV training and testing partitions from the [UNSW-NB15 project](https://research.unsw.edu.au/projects/unsw-nb15-dataset), subject to its applicable terms. Store the unmodified files in `datasets/`:

- `UNSW_NB15_training-set.csv` (175,341 records)
- `UNSW_NB15_testing-set.csv` (82,332 records)

See `validation/Dataset_Checksums.csv` for exact original file hashes and byte counts. The final benchmark engine checks these hashes before processing. The data represent an international benchmark, not Ghanaian traffic. Raw data, individual predictions, record-level labels and fitted models are intentionally omitted pending redistribution review. Keep generated record-level outputs local.
