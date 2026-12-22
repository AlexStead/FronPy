"""
Replication code for publications whose results were produced with FronPy.

Nothing here runs on import. Each module provides a main() function to call
explicitly, or can be run from the command line with `python -m`:

    stead2024_jpa   Stead AD. 2024. Maximum likelihood estimation of normal-gamma
                    and normal-Nakagami stochastic frontier models. Journal of
                    Productivity Analysis. https://doi.org/10.1007/s11123-024-00742-2

                    python -m fronpy.replication.stead2024_jpa --outdir stead2024_results

    stead2024_extensions
                    Extensions of that replication, not in the paper, with the same
                    datasets: the paper's models with numerical likelihoods, with
                    Student's t noise, and panel models for the rice farms.

                    python -m fronpy.replication.stead2024_extensions --outdir stead2024_extensions
"""
