"""
Repository Path & File Resolution Utility.
Provides automatic detection for data, results, and source directories
whether running from repo root, from src/, or within a Jupyter notebook.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, '..'))

def get_data_path(filename='construction_osha_dataset.csv'):
    candidates = [
        os.path.join(REPO_ROOT, 'data', filename),
        os.path.join(HERE, '..', 'data', filename),
        os.path.join(HERE, 'data', filename),
        os.path.join(HERE, filename),
        os.path.join('data', filename),
        filename
    ]
    for c in candidates:
        if os.path.exists(c):
            return os.path.abspath(c)
    return os.path.join(REPO_ROOT, 'data', filename)

def get_results_path(filename):
    candidates = [
        os.path.join(REPO_ROOT, 'results', filename),
        os.path.join(HERE, '..', 'results', filename),
        os.path.join(HERE, 'results', filename),
        os.path.join(HERE, filename),
        os.path.join('results', filename),
        filename
    ]
    for c in candidates:
        if os.path.exists(c):
            return os.path.abspath(c)
    target_dir = os.path.join(REPO_ROOT, 'results')
    os.makedirs(target_dir, exist_ok=True)
    return os.path.join(target_dir, filename)
