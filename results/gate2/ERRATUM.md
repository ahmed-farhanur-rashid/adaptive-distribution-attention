# Gate 2 recall comparison correction

The final fixed-halves measurements replace the initial measurements after the Inductor partial-block fix. The milestone's accuracy table uses the final runs, but the opening sentence and paired-comparison paragraph inadvertently quoted the earlier fixed-halves differences. Across seeds 17, 23 and 37, soft2 minus fixed halves was **−0.78, −1.37 and 0.00 percentage points**, respectively, averaging **−0.72 points** with a paired item-bootstrap 95% interval of **[−1.82, +0.39]**. Soft2 lost on two seeds and tied on one. The no-go decision stands. [Final paired comparisons](recall_summary.json)

The recorded Gate 2 regression run passed 38 CPU tests and 15 CUDA tests. One inherited BF16 gradient case for combined adaptive threshold and score factorization remained an expected failure. Gate 2 disabled adaptive thresholds. [Run provenance](provenance.json)
