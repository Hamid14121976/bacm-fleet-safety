# BACM: Bayesian Action-Component Modeling of municipal fleet-safety actions

Reproducible code for the paper "Bayesian Action-Component Modeling of Vehicle-Safety Technologies and Fleet-Operation Strategies in Municipal Road Safety Plans".

## Install
    pip install -r requirements.txt

## Reproduce the results (fixed seeds)
| Command | Output | Paper section |
|---|---|---|
| python run_study.py case | case.json | 5.1, Figure 1 |
| python run_study.py sim 60 200 | sim_J60.json | 5.2 |
| python run_study.py sim 120 200 | sim_J120.json | 5.2, Figure 2 |
| python run_study.py sim 240 200 | sim_J240.json | 5.2, Figure 2 |
| python power3.py | power3.json | 5.3 |
| python power4.py | power4.json | 5.3 |

bacm.py holds the model (EB stage 1, Gibbs sampler) and is imported by the other scripts.
power.py is a supplementary BACM-only power check; no table in the paper depends on it.
