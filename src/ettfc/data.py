"""Shared data pipeline for all models.

TODO:
- load data/ETTh1.csv
- chronological 12/4/4-month split (8640 / 2880 / 2880 hours)
- z-score with train-split mean/std only
- sliding windows (L=96 input, T output), keep ALL test windows
"""
