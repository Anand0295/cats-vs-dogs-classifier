# Cats vs Dogs Image Classifier - Visual Feature ML

## About Project

Cats vs Dogs Image Classifier extracts 10 quantitative visual features from uploaded JPG, PNG, or WEBP images using **Pillow** and **NumPy** (RGB channel means and standard deviations, edge density, warm color bias, and center luminance contrast).

A `RandomForestClassifier` (`scikit-learn`) predicts whether the uploaded image is a Cat or Dog and displays class confidence alongside the extracted feature table.

## Key Features

- **r_mean / g_mean / b_mean:** Mean normalized RGB channel intensities.
- **r_std / g_std / b_std:** Color variance across each RGB channel.
- **edge_mean / edge_std:** Edge-map density and variance via Pillow `FIND_EDGES`.
- **warm_bias / center_contrast:** Red-minus-blue color warmth and center-crop contrast.

## Potential Applications

- Lightweight image feature extraction and classification without heavy GPU dependencies.
- Educational computer-vision feature engineering demonstration.

## Learning Objectives

- Extract interpretable color, edge, and texture features from images using Pillow and NumPy.
- Deploy a fast, cloud-resilient image classifier on Streamlit Community Cloud.

## Project Characteristics

- **Input:** User-uploaded JPG, PNG, or WEBP images
- **Features:** 10 numerical visual descriptors
- **Domain:** Computer Vision and Applied Machine Learning

This project is structured for reproducible exploration and clean deployment on Streamlit Community Cloud.

## Live App

[https://anand0295-cats-vs-dogs-classifier-app-coueoj.streamlit.app/](https://anand0295-cats-vs-dogs-classifier-app-coueoj.streamlit.app/)
