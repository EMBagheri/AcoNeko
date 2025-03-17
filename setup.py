from setuptools import setup, find_packages

setup(
    name='acoNeko',
    version='0.1.2',
    packages=find_packages(),
    install_requires=[
        'h5py',
        'numpy',
        'pyyaml',
        'scipy',
        'matplotlib',
        'mpi4py',
        'pandas'
    ],
    entry_points={
        'console_scripts': [
            'run_acoNeko=scripts.run_acoNeko:main',
            'convert2wav=scripts.convert2wav:main',
            'concatenate_sources=scripts.concatenate_sources:main',
            'spec_plot=scripts.spec_plot:main',
            'csv_plotter=scripts.csv_plotter:main',
            'record_micArray=scripts.record_micArray:main',
            'inspect_hdf5=tests.test_hdf5:main',
            'sourceFile_2_xdmf=scripts.sourceFile_2_xdmf:main',
            'micArray_2_xdmf=scripts.micArray_2_xdmf:main',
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
