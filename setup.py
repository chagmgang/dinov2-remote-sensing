import setuptools

inference_requirements = [
    'numpy>=1.26,<3',
    'Pillow>=10,<14',
    'torch>=2.5.1,<3',
    'torchvision>=0.20.1,<1',
    'transformers==4.52.4',
    'timm>=0.9.12,<1.1',
    'scikit-learn>=1.5,<2',
]

setuptools.setup(
    name='dinov2',
    version='0.0.1',
    author='ChaKeumgang',
    author_email='chagmgang@gmail.com',
    include_package_data=False,
    packages=setuptools.find_packages(),
    python_requires='>=3.10',
    extras_require={
        'inference': inference_requirements,
        'mcp': inference_requirements + ['mcp>=1.12,<2'],
        'dev': ['pytest>=8', 'PyYAML>=6'],
    },
    entry_points={'console_scripts': [
        'dinov2-rs=dinov2.inference.cli:main',
        'dinov2-rs-mcp=dinov2.inference.mcp_server:main',
    ]},
)
