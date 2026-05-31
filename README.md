# Secondary Structure Element Count Prediction from PDB Data

## Overview

This program builds machine learning models to predict the number of secondary structure elements (alpha-helices, beta-sheets, and coil regions) in a protein. It predicts the count of individual structural elements per protein using features derived from the protein sequence and experimental structure. This project was for a statistical project for Statistical Computing for Machine Learning and Artificial Intelligence (STAT 421) at VCU for Spring 2026. 

## Dataset Source

**Original Dataset:** RCSB PDB Human Macromolecular Structure Dataset  
**Source:** Kaggle - Samira Alipour  
**URL:** https://www.kaggle.com/datasets/samiraalipour/rcsb-pdb-macromolecular-structure-dataset

This dataset contains macromolecular structure information from the RCSB Protein Data Bank (PDB), including:
- Protein identifiers (PDB ID)
- Sequence information
- Experimental metadata (resolution, R-factors)
- Structural features (number of residues, chains, molecular weight)
- Secondary structure counts (Helix, Sheet, Coil)

## Problem Type

- **Task:** Regression (multi-output, trained separately for each target)
- **Input Features:** Structural metadata and sequence-derived features
- **Target Variables:** Helix count, Sheet count, Coil count

## Feature Engineering

### Original Structural Features
- Number of Residues
- Molecular Weight per Deposited Model
- R Free
- R Work
- Number of Chains
- Oligomeric Count
- Disulfide Bond Count
- Average B Factor

### Sequence-Derived Features
The program extracts the following from the Sequence column:
- Sequence length
- Glycine, proline, and alanine counts
- Hydrophobic amino acid count
- Charged amino acid count
- Helix promoters and breakers
- Sheet promoters and breakers

## Data Processing Steps

1. Remove rows with missing target values (Helix, Sheet, Coil)
2. Group by unique PDB ID to keep distinct proteins
3. Extract sequence features from the Sequence column
4. Impute missing values using median strategy
5. Normalize features using StandardScaler
6. Split data into 80% training and 20% testing sets

## Models Used

Three separate XGBoost Regressor models are trained with identical hyperparameters:
- n_estimators: 200
- learning_rate: 0.1
- max_depth: 6
- subsample: 0.8
- colsample_bytree: 0.8
- eval_metric: rmse

## Evaluation Metrics

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)
- Percent Error (MAE / mean of target)
- 5-fold Cross-validation R² scores

## Output Files

The program generates the following PNG images:
- `helix_prediction.png` - Actual vs predicted helix counts
- `sheet_prediction.png` - Actual vs predicted sheet counts
- `coil_prediction.png` - Actual vs predicted coil counts
- `feature_importance.png` - Top 15 feature importance bar chart

## Example Predictions

The program demonstrates predictions for specific PDB IDs:
- 6SJZ
- 5C37
- 7M4C
- 7M4F

For each protein, it outputs:
- Total residues
- Actual vs predicted counts for helices, sheets, and coils
- Prediction error

## Dependencies

- pandas
- numpy
- scikit-learn
- xgboost
- matplotlib
- seaborn

## Usage

1. Place the CSV file `RCSB_PDB_Macromolecular_Structure_Dataset_with_Structural_Features.csv` in the working directory
2. Run the script
3. Review console output for performance metrics
4. Check generated PNG files for visualizations

## Summary of Results

The program outputs:
- Dataset statistics (number of proteins, average residue count)
- Element count statistics (mean, standard deviation, range for helices, sheets, coils)
- Model performance metrics for each structural element
- Top 3 most important features for prediction
- Cross-validation scores
