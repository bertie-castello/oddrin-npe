# Core model runners

These are the four canonical simulator families. Every runner accepts the same
pipeline arguments, for example `--stage all --device cpu --seed 31`.

| Runner | Model |
|---|---|
| `run_univariate_gaussian.py` | univariate Gaussian |
| `run_univariate_student_t.py` | univariate Student-t |
| `run_multivariate_gaussian.py` | joint-impact Gaussian |
| `run_multivariate_student_t.py` | joint-impact Student-t |

Use `oddrin-npe run --list` for the full result registry.
