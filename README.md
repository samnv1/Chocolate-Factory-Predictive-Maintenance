# Chocolate-Factory-Predictive-Maintenance
AI-powered predictive maintenance system for chocolate manufacturing industries using machine learning.
# Chocolate Factory Predictive Maintenance System

## Project Overview

The Chocolate Factory Predictive Maintenance System is an AI-powered application designed to predict machine maintenance requirements in a chocolate manufacturing environment.

The system uses machine learning to analyze operational parameters and identify machines that may require maintenance. It also calculates maintenance priority scores to help industries prioritize maintenance activities.

## Problem Statement

Unexpected machine failures can interrupt production, increase maintenance costs and reduce operational efficiency.

This project aims to improve maintenance planning through predictive analytics and machine learning.

## Key Features

- Predictive machine maintenance using Machine Learning.
- Random Forest Classification model.
- Machine health and risk analysis.
- Automated maintenance priority calculation.
- Critical, High, Medium and Low priority classification.
- Machine search functionality.
- Spare part availability information.

## Technologies Used

- Python
- Flask
- Pandas
- Scikit-learn
- Machine Learning
- HTML
- CSS
- JavaScript

## Machine Learning Model

The project uses a Random Forest Classifier to predict whether a machine requires maintenance.

The model considers parameters such as:

- Temperature
- Vibration
- Motor Current
- Pressure
- Speed
- Production Hours
- Machine Age
- Failure History
- Maintenance History
- Machine Availability

## Priority Calculation

Machines are assigned priority levels based on:

- Machine learning predictions.
- Risk level.
- Operational criticality.
- Previous maintenance history.
- Machine availability.

The final priority categories are:

- CRITICAL
- HIGH
- MEDIUM
- LOW

## Project Structure

- app.py – Flask application.
- machine_maintenance.py – Model training and evaluation.
- chocolate_factoryy_dataset.csv – Dataset.
- model.pkl – Trained machine learning model.
- columns.pkl – Model feature columns.
- templates/ – HTML templates.
- static/ – CSS, JavaScript and images.

## Installation and Execution

1. Clone the repository.

2. Install the required dependencies:

   pip install -r requirements.txt

3. Run the Flask application:

   python app.py

4. Open the local application in your browser:

   http://127.0.0.1:5000

## Hackathon Project

Developed as part of the TCS Hackathon.

## Author

Samanvi Tummala
