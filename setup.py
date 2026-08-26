from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).parent

setup(
    name="us3d",
    version="1.1.0",
    description="Ultrasound serial-plane 3D reconstruction for fixed samples",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url="https://github.com/HugoLecaPro/ultrasound-3d-reconstruction",
    packages=find_packages(),
    install_requires=[
        "SimpleITK>=2.2",
        "numpy>=1.23",
        "scipy>=1.9",
        "trimesh>=4.0",
        "networkx>=3.0",
        "matplotlib>=3.6",
    ],
    extras_require={"viewer": ["pyvista>=0.44", "pyvistaqt>=0.11", "PySide6>=6.5"]},
    python_requires=">=3.9",
)
