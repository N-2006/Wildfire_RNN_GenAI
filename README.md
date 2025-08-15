# Wildfire Tool

## 1. Overview
A significant increase in frequency of wildfires has been noticed all around the world in the past decades due to climate change. Climate change intensifies heatwaves and droughts, causing vegetation to dry out and fuel wildfires. (Wikipedia, 2024) Indeed, it is estimated that climate-exacerbated wildfires cost the US between 394 to 893 billion US dollar each year (Committee, 2023). As a result, studying more wildfires will help us reduce its enormous societal and environmental costs.

Given the significant increase in available environmental data, ML approaches have been applied to a variety of wildfire-related problems, such as fire detection and prediction. Here, we focus on predicting fire growth and burned surface. One of the main issues facing current research on wildfire forecasting is creating effective surrogate models. This project's objective is to create a complete system that uses data assimilation, generative AI, and recurrent neural networks (RNN) to forecast wildfire behaviour. This approach will improve prediction accuracy and offer useful insights by using satellite imaging and past wildfire data.(Arrucci,2024)

The purpose of the `wildfire_tool` package is to:

  (a) Build a surrogate RNN model of a wildfires predictive model. 

  (b) Use a generative AI method to train a wildfires generative model.

  (c) Perform Data Assimilation with the results of both models. 

Ultimately, the aim of `wildfire_tool` is to become a holistic tool to assess and analyse wildfire risk.

## 2. Software Installation Guide

- Start by installing the package:

```bash 
git clone https://github.com/ese-msc-2023/acds3-wildfire-zaca
```

- The environment can be installed using:
```bash
conda env create -f environment.yml
```

- The environment will be named wildfire_tool. Activate the environment using:

```bash
conda activate wildfire_tool
```

## 3. Data used

The data used for this project is not included within the package and has to be downloaded independently.

The data is the following:
- Model data (already pre-processed):
  - Ferguson_fire_train: training data obtained from wildfires simulations
  - Ferguson_fire_test: similar to Ferguson_fire_train but obtained from different simulations.
  - Ferguson_fire_background: model data to be used for the data assimilation.


- Satellite data (already pre-processed as well):
  - Ferguson_fire_obs: Observation data at different days after ignition (only one trajectory).

## 4. Package Structure

The main functionality of this package can be explored using **3 notebooks**:

`Objective1.ipynb` : check and run the wildfire prediction model.
`Objective2.ipynb` : check and run the wildfire generative model.
`Objective3.ipynb` : check and run the Data Assimilation process. This notebook is further split in two depending on  data from assimilation on Objective 1 or 2.

The notebooks call on modules within the following files:

`da.py` - modules for Data Assimilation.
`dataset.py` - modules for processing the wildfire data.
`models.py` - contains the final models of Objective 1 and 2.
`utils.py` - contains different tools for visualisation, mse or setting device.

---

Other minor files include the test files and the `other_models` folder, which include different models tested for Objective 1 and 2. 

The user is invited to follow the order of the notebooks for an optimal workflow.

## 5. (Auto) Documentation

This package includes a basic [Sphinx](https://www.sphinx-doc.org) documentation. On systems with Sphinx installed, this can be built by running:

```bash
cd docs 
make html
```

Then viewing the generated `index.html` file in the `docs/html` directory in your browser.

## 6. Testing

There exists tests that run automatically when pushing to github:

- flake8 tests
- pytest: these tests ensure that the main functions from each python file called by the notebooks returns the expected output. These can also be run locally by running on the terminal:

```bash
pytest . 
```

