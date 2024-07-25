from setuptools import setup, find_packages

setup(
    name='acoNeko',
    version='0.1.0',
    packages=find_packages(),
    install_requires=[
        'h5py',
        'numpy',
        'tqdm',
        'pyyaml',
        'scipy',
        'matplotlib',
        'mpi4py',
    ],
    entry_points={
        'console_scripts': [
            'run_acouNeko=acoNeko.run_acouNeko:main',
        ],
    },
    author='Eman Bagheri',
    author_email='eman.m.bagheri@fau.de',
    description='A package for aeroacoustics simulation with Neko',
    license='MIT',
    url='https://github.com/EMBagheri/acoNeko',
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
    ],
)
