#!/usr/bin/env python3
"""
Setup script for Lightweight Occupancy Network.

Install with:
    pip install -e .
    pip install -e ".[dev]"  # With dev dependencies
    pip install -e ".[export]"  # With export dependencies
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_path = Path(__file__).parent / "README.md"
long_description = readme_path.read_text() if readme_path.exists() else ""

# Core dependencies
install_requires = [
    "torch>=2.0.0",
    "torchvision>=0.15.0",
    "numpy>=1.21.0",
    "opencv-python>=4.5.0",
    "Pillow>=9.0.0",
]

# Optional dependencies
extras_require = {
    "dev": [
        "pytest>=7.0.0",
        "pytest-cov>=4.0.0",
        "black>=23.0.0",
        "isort>=5.12.0",
        "flake8>=6.0.0",
        "mypy>=1.0.0",
    ],
    "logging": [
        "wandb>=0.15.0",
        "tensorboard>=2.10.0",
    ],
    "export": [
        "onnx>=1.14.0",
        "onnxruntime>=1.15.0",
        "onnx-simplifier>=0.4.0",
    ],
    "docs": [
        "sphinx>=6.0.0",
        "sphinx-rtd-theme>=1.2.0",
    ],
}

# All optional dependencies
extras_require["all"] = list(set(
    dep for deps in extras_require.values() for dep in deps
))

setup(
    name="occupancy-network",
    version="1.0.0",
    author="Occupancy Network Team",
    author_email="team@example.com",
    description="Lightweight 3D Occupancy Network for Autonomous Driving",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/example/occupancy-network",
    packages=find_packages(),
    package_dir={"": "."},
    python_requires=">=3.8",
    install_requires=install_requires,
    extras_require=extras_require,
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
    ],
    keywords=[
        "occupancy",
        "3d-perception",
        "autonomous-driving",
        "computer-vision",
        "deep-learning",
        "pytorch",
    ],
    entry_points={
        "console_scripts": [
            "occ-train=scripts.train:main",
            "occ-benchmark=scripts.benchmark:main",
            "occ-export-onnx=scripts.export_onnx:main",
            "occ-export-coreml=scripts.export_coreml:main",
            "occ-export-tensorrt=scripts.export_tensorrt:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
