from setuptools import setup, find_packages

setup(
    name="python-ml-data-pipeline-291",
    version="0.1.0",
    description="A medium python ml data pipeline project",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
)
