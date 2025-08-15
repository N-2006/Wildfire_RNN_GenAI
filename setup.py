#!/usr/bin/env python

from setuptools import setup, find_packages

with open("requirements.txt") as requirement_file:
    requirements = requirement_file.read().split()

setup(
    name="wildfire_tool",
    version="1.0",
    description="Predicting Wildfire Spread using Machine Learning",
    author="Wildfire project Team Zaca",
    packages=find_packages(),
    install_requires=requirements
)