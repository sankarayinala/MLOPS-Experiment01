from setuptools import setup, find_packages

with open("requirements.txt") as f:
    requirements = f.read().splitlines()

setup(
    name="MLOPS-PROJECT-01",
    version="0.1.0",
    author="Sankar Ayinala",
    description="A sample MLOps project",
    packages=find_packages(),
    install_requires=requirements,
)