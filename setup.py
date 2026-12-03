
from pathlib import Path
from setuptools import find_packages, setup

requirements = [
    line.strip()
    for line in Path("requirements.txt").read_text().splitlines()
    if line.strip() and not line.strip().startswith("#")
    and line.strip() != "-e ."
]

setup(
    name="student-performance-predictor",
    version="0.1.0",
    packages=find_packages(),
    install_requires=requirements
)
