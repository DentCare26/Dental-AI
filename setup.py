"""
Dental AI - RT-DETRv2 + Swin-L Multi-task Model
Datasets: DENTEX, Rehman et al., UFBA
Tasks: Quadrant detection, Tooth FDI enumeration + segmentation, Disease classification
"""

from setuptools import setup, find_packages

setup(
    name="dental_ai",
    version="0.1.0",
    packages=find_packages(),
    python_requires=">=3.10",
)
