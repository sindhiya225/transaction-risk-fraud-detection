from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="transaction-risk-fraud-detection",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="An end-to-end fintech analytics system for transaction risk and fraud detection",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/transaction-risk-fraud-detection",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Financial and Insurance Industry",
        "Topic :: Office/Business :: Financial",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=22.3.0",
            "flake8>=5.0.0",
            "pre-commit>=2.20.0",
        ],
        "api": [
            "fastapi>=0.85.0",
            "uvicorn>=0.18.0",
            "gunicorn>=20.1.0",
        ],
        "dashboard": [
            "streamlit>=1.22.0",
            "plotly>=5.10.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "fraud-detection-api=src.api.app:main",
            "fraud-detection-train=src.models.trainer:main",
            "fraud-detection-dashboard=monitoring.dashboard:main",
            "generate-sample-data=data.sample_data_generator:main",
        ],
    },
    package_data={
        "transaction_risk_fraud_detection": [
            "configs/*.yaml",
            "models/*.pkl",
        ],
    },
    include_package_data=True,
)