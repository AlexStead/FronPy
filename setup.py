from setuptools import setup, find_namespace_packages

setup(
    name="fronpy",
    version="1.1.0",
    description="Stochastic frontier analysis in Python",
    author="Alexander D. Stead",
    author_email="a.d.stead@leeds.ac.uk",
    include_package_data=True,
    # fronpy/data and fronpy/misc hold data files only (no __init__.py), so they are included as namespace
    # packages, with their files given in package_data
    packages=find_namespace_packages(include=['fronpy', 'fronpy.*'], exclude=['*.__pycache__']),
    package_data={
        'fronpy.data': ['*.csv'],
        'fronpy.misc': ['*.ico', '*.png'],
    },
    # the oldest versions tested are those given (with Python 3.11), and the newest tested were numpy 2.4,
    # scipy 1.17, pandas 3.1, formulaic 1.2, statsmodels 0.15, mpmath 1.4 and matplotlib 3.11; the code needs
    # Python 3.9 or later
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24",
        "scipy>=1.10",
        "pandas>=1.5",
        "formulaic>=1.0.2",
        "statsmodels>=0.14.0",
        "mpmath>=1.3.0",
        "matplotlib>=3.7.1"
    ],
)
