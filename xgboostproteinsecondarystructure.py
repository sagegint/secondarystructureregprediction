import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.impute import SimpleImputer
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Load the data
data = pd.read_csv("RCSB_PDB_Macromolecular_Structure_Dataset_with_Structural_Features.csv")


print("SECONDARY STRUCTURE ELEMENT COUNT PREDICTION")
print("Predicting the NUMBER of alpha-helices, beta-sheets, and coil regions")
print("(Helix, Sheet, Coil columns interpreted as element counts)")

# Define input features (excluding Experimental Method)
input_features = [
    'Number of Residues',
    'Molecular Weight per Deposited Model',
    'R Free',
    'R Work',
    'Number of Chains',
    'Oligomeric Count',
    'Disulfide Bond Count per Deposited Model',
    'Average B Factor'
]

# Target features (ELEMENT COUNTS - number of individual structures)
target_features = ['Helix', 'Sheet', 'Coil']

# Remove rows with missing target values
structure_data = data[data[target_features].notna().all(axis=1)].copy()
print(f"\nRows with complete secondary structure data: {len(structure_data)}")

# Get unique proteins
unique_structures = structure_data.groupby('PDB ID').first().reset_index()
print(f"Unique proteins: {len(unique_structures)}")

# Prepare features and targets
X = unique_structures[input_features].copy()
y_helix = unique_structures['Helix'].copy()    # Number of helices 
y_sheet = unique_structures['Sheet'].copy()    # Number of sheets 
y_coil = unique_structures['Coil'].copy()      # Number of coils 
total_residues = unique_structures['Number of Residues'].copy()


print("DERIVED STATISTICS (Elements per protein)")

print(f"\nHelix Elements:")
print(f"  Range: {y_helix.min():.0f} - {y_helix.max():.0f} helices")
print(f"  Mean: {y_helix.mean():.1f} helices")
print(f"  Median: {np.median(y_helix):.1f} helices")

print(f"\nSheet Elements:")
print(f"  Range: {y_sheet.min():.0f} - {y_sheet.max():.0f} sheets")
print(f"  Mean: {y_sheet.mean():.1f} sheets")
print(f"  Median: {np.median(y_sheet):.1f} sheets")

print(f"\nCoil Elements:")
print(f"  Range: {y_coil.min():.0f} - {y_coil.max():.0f} coils")
print(f"  Mean: {y_coil.mean():.1f} coils")
print(f"  Median: {np.median(y_coil):.1f} coils")

# ============================================================
# SEQUENCE FEATURE ENGINEERING
# ============================================================


print("SEQUENCE FEATURE ENGINEERING")

# Extract sequence features from the Sequence column
def extract_sequence_features(sequence):
    if pd.isna(sequence):
        return pd.Series({
            'seq_length': 0, 
            'glycine_count': 0, 
            'proline_count': 0, 
            'alanine_count': 0,
            'hydrophobic_count': 0, 
            'charged_count': 0,
            'helix_promoters': 0,
            'sheet_promoters': 0,
            'helix_breakers': 0,
            'sheet_breakers': 0
        })
    
    seq_str = str(sequence).upper()
    
    helix_promoters = sum(seq_str.count(aa) for aa in 'ALM ERK')
    sheet_promoters = sum(seq_str.count(aa) for aa in 'VIYCWFT')
    helix_breakers = sum(seq_str.count(aa) for aa in 'PGS DN')
    sheet_breakers = sum(seq_str.count(aa) for aa in 'PGDNR')
    
    return pd.Series({
        'seq_length': len(seq_str),
        'glycine_count': seq_str.count('G'),
        'proline_count': seq_str.count('P'),
        'alanine_count': seq_str.count('A'),
        'hydrophobic_count': sum(seq_str.count(aa) for aa in 'AILMFWYV'),
        'charged_count': sum(seq_str.count(aa) for aa in 'RKED'),
        'helix_promoters': helix_promoters,
        'sheet_promoters': sheet_promoters,
        'helix_breakers': helix_breakers,
        'sheet_breakers': sheet_breakers
    })

# Apply sequence feature extraction
print("Extracting sequence features (this may take a moment)...")
sequence_features = unique_structures['Sequence'].apply(extract_sequence_features)

# Add sequence features to input
X_with_seq = pd.concat([X, sequence_features], axis=1)
print(f"Added sequence features: {list(sequence_features.columns)}")

# Update input features list
all_input_features = input_features + list(sequence_features.columns)
print(f"\nTotal input features: {len(all_input_features)}")

# ============================================================
# PREPARE DATA FOR MODELING
# ============================================================

# Prepare feature matrix
X_final = X_with_seq[all_input_features].copy()

# Handle missing values
print(f"\nMissing values before imputation:")
missing_counts = X_final.isnull().sum()
print(missing_counts[missing_counts > 0])

imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X_final)

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

# Split data
X_train, X_test, y_helix_train, y_helix_test = train_test_split(X_scaled, y_helix, test_size=0.2, random_state=42)
_, _, y_sheet_train, y_sheet_test = train_test_split(X_scaled, y_sheet, test_size=0.2, random_state=42)
_, _, y_coil_train, y_coil_test = train_test_split(X_scaled, y_coil, test_size=0.2, random_state=42)

print(f"\nTraining set: {len(X_train)} proteins")
print(f"Test set: {len(X_test)} proteins")

# ============================================================
# TRAIN XGBOOST MODELS
# ============================================================

print("TRAINING XGBOOST MODELS")

# Model for Helix count
helix_model = xgb.XGBRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric='rmse'
)
helix_model.fit(X_train, y_helix_train)

# Model for Sheet count
sheet_model = xgb.XGBRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric='rmse'
)
sheet_model.fit(X_train, y_sheet_train)

# Model for Coil count
coil_model = xgb.XGBRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric='rmse'
)
coil_model.fit(X_train, y_coil_train)

# ============================================================
# PREDICTIONS AND EVALUATION
# ============================================================

# Helix predictions
y_helix_pred = helix_model.predict(X_test)
helix_mae = mean_absolute_error(y_helix_test, y_helix_pred)
helix_r2 = r2_score(y_helix_test, y_helix_pred)
helix_rmse = np.sqrt(mean_squared_error(y_helix_test, y_helix_pred))

# Sheet predictions
y_sheet_pred = sheet_model.predict(X_test)
sheet_mae = mean_absolute_error(y_sheet_test, y_sheet_pred)
sheet_r2 = r2_score(y_sheet_test, y_sheet_pred)
sheet_rmse = np.sqrt(mean_squared_error(y_sheet_test, y_sheet_pred))

# Coil predictions
y_coil_pred = coil_model.predict(X_test)
coil_mae = mean_absolute_error(y_coil_test, y_coil_pred)
coil_r2 = r2_score(y_coil_test, y_coil_pred)
coil_rmse = np.sqrt(mean_squared_error(y_coil_test, y_coil_pred))

print("\n" + "="*70)
print("MODEL PERFORMANCE (Predicting Element Counts)")
print("="*70)

print(f"\nHelix Count (Number of alpha-helices):")
print(f"  MAE: {helix_mae:.2f} helices")
print(f"  RMSE: {helix_rmse:.2f} helices")
print(f"  R² Score: {helix_r2:.4f}")
print(f"  Percent Error: {helix_mae/y_helix.mean()*100:.1f}%")

print(f"\nSheet Count (Number of beta-sheets):")
print(f"  MAE: {sheet_mae:.2f} sheets")
print(f"  RMSE: {sheet_rmse:.2f} sheets")
print(f"  R² Score: {sheet_r2:.4f}")
print(f"  Percent Error: {sheet_mae/y_sheet.mean()*100:.1f}%")

print(f"\nCoil Count (Number of coil regions):")
print(f"  MAE: {coil_mae:.2f} coils")
print(f"  RMSE: {coil_rmse:.2f} coils")
print(f"  R² Score: {coil_r2:.4f}")
print(f"  Percent Error: {coil_mae/y_coil.mean()*100:.1f}%")

# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print("FEATURE IMPORTANCE (Average across all structure types)")

feature_importance = pd.DataFrame({
    'feature': all_input_features,
    'Helix_imp': helix_model.feature_importances_,
    'Sheet_imp': sheet_model.feature_importances_,
    'Coil_imp': coil_model.feature_importances_,
    'avg_importance': (helix_model.feature_importances_ + 
                       sheet_model.feature_importances_ + 
                       coil_model.feature_importances_) / 3
}).sort_values('avg_importance', ascending=False)

print("\nTop 15 Most Important Features:")
print("-"*60)
for i, row in feature_importance.head(15).iterrows():
    print(f"{row['feature']:35s} : {row['avg_importance']:.4f}")

# ============================================================
# CROSS-VALIDATION
# ============================================================

print("\n" + "="*70)
print("CROSS-VALIDATION (5-fold)")
print("="*70)

cv_model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
cv_scores_helix = cross_val_score(cv_model, X_scaled, y_helix, cv=5, scoring='r2')
cv_scores_sheet = cross_val_score(cv_model, X_scaled, y_sheet, cv=5, scoring='r2')
cv_scores_coil = cross_val_score(cv_model, X_scaled, y_coil, cv=5, scoring='r2')

print(f"\nCross-validation R² scores:")
print(f"  Helix Count: {cv_scores_helix.mean():.4f} (+/- {cv_scores_helix.std() * 2:.4f})")
print(f"  Sheet Count: {cv_scores_sheet.mean():.4f} (+/- {cv_scores_sheet.std() * 2:.4f})")
print(f"  Coil Count:  {cv_scores_coil.mean():.4f} (+/- {cv_scores_coil.std() * 2:.4f})")

# ============================================================
# EXAMPLE PREDICTIONS
# ============================================================

print("\n" + "="*70)
print("EXAMPLE PREDICTIONS (Element Counts)")
print("="*70)

def predict_element_counts(pdb_id):
    protein_data = unique_structures[unique_structures['PDB ID'] == pdb_id]
    
    if len(protein_data) == 0:
        print(f"PDB ID {pdb_id} not found")
        return
    
    # Get features
    features = protein_data[input_features].copy()
    
    # Add sequence features
    seq_features = protein_data['Sequence'].apply(extract_sequence_features)
    for col in seq_features.columns:
        features[col] = seq_features[col].values[0]
    
    # Ensure correct column order
    features = features[all_input_features]
    features_imputed = imputer.transform(features)
    features_scaled = scaler.transform(features_imputed)
    
    # Get actual values (element counts)
    actual_helix = protein_data['Helix'].iloc[0]
    actual_sheet = protein_data['Sheet'].iloc[0]
    actual_coil = protein_data['Coil'].iloc[0]
    
    # Predict
    pred_helix = helix_model.predict(features_scaled)[0]
    pred_sheet = sheet_model.predict(features_scaled)[0]
    pred_coil = coil_model.predict(features_scaled)[0]
    
    print(f"\nPDB: {pdb_id}")
    print(f"  Total residues: {protein_data['Number of Residues'].iloc[0]:.0f}")
    print(f"  Helices - Actual: {actual_helix:.0f}, Predicted: {pred_helix:.0f}, Error: {abs(actual_helix - pred_helix):.0f}")
    print(f"  Sheets  - Actual: {actual_sheet:.0f}, Predicted: {pred_sheet:.0f}, Error: {abs(actual_sheet - pred_sheet):.0f}")
    print(f"  Coils   - Actual: {actual_coil:.0f}, Predicted: {pred_coil:.0f}, Error: {abs(actual_coil - pred_coil):.0f}")

# Test with example PDBs
test_pdbs = ['6SJZ', '5C37', '7M4C', '7M4F']
for pdb_id in test_pdbs:
    predict_element_counts(pdb_id)

# ============================================================
# VISUALIZATIONS - SEPARATE GRAPHS (each saved individually)
# ============================================================

# Graph 1: Helix Count - Actual vs Predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_helix_test, y_helix_pred, alpha=0.5, edgecolors='k', linewidth=0.5, color='coral')
plt.plot([y_helix_test.min(), y_helix_test.max()], [y_helix_test.min(), y_helix_test.max()], 'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Actual Helix Count')
plt.ylabel('Predicted Helix Count')
plt.title(f'Helix Count Prediction\nR² = {helix_r2:.3f}, MAE = {helix_mae:.1f}')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('helix_prediction.png', dpi=150, bbox_inches='tight')
plt.show()

# Graph 2: Sheet Count - Actual vs Predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_sheet_test, y_sheet_pred, alpha=0.5, edgecolors='k', linewidth=0.5, color='lightgreen')
plt.plot([y_sheet_test.min(), y_sheet_test.max()], [y_sheet_test.min(), y_sheet_test.max()], 'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Actual Sheet Count')
plt.ylabel('Predicted Sheet Count')
plt.title(f'Sheet Count Prediction\nR² = {sheet_r2:.3f}, MAE = {sheet_mae:.1f}')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('sheet_prediction.png', dpi=150, bbox_inches='tight')
plt.show()

# Graph 3: Coil Count - Actual vs Predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_coil_test, y_coil_pred, alpha=0.5, edgecolors='k', linewidth=0.5, color='skyblue')
plt.plot([y_coil_test.min(), y_coil_test.max()], [y_coil_test.min(), y_coil_test.max()], 'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Actual Coil Count')
plt.ylabel('Predicted Coil Count')
plt.title(f'Coil Count Prediction\nR² = {coil_r2:.3f}, MAE = {coil_mae:.1f}')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('coil_prediction.png', dpi=150, bbox_inches='tight')
plt.show()

# Graph 4: Feature Importance Bar Plot
plt.figure(figsize=(12, 8))
top_features = feature_importance.head(15)
colors = plt.cm.viridis(np.linspace(0, 1, len(top_features)))
plt.barh(range(len(top_features)), top_features['avg_importance'].values, color=colors)
plt.yticks(range(len(top_features)), top_features['feature'].values, fontsize=10)
plt.xlabel('Average Importance')
plt.title('Top 15 Features for Secondary Structure Element Count Prediction')
plt.gca().invert_yaxis()
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# SUMMARY
# ============================================================

print("SUMMARY OF RESULTS")

print(f"""
SECONDARY STRUCTURE ELEMENT COUNT PREDICTION

DATASET STATISTICS:
- Total proteins analyzed: {len(unique_structures):,}
- Average protein size: {total_residues.mean():.1f} residues

ELEMENT COUNT STATISTICS (per protein):
- Helices: {y_helix.mean():.1f} ± {y_helix.std():.1f} (range: {y_helix.min():.0f}-{y_helix.max():.0f})
- Sheets:  {y_sheet.mean():.1f} ± {y_sheet.std():.1f} (range: {y_sheet.min():.0f}-{y_sheet.max():.0f})
- Coils:   {y_coil.mean():.1f} ± {y_coil.std():.1f} (range: {y_coil.min():.0f}-{y_coil.max():.0f})

MODEL PERFORMANCE (Element Count Prediction):
1. Helix Count: R² = {helix_r2:.3f}, MAE = {helix_mae:.1f} helices ({helix_mae/y_helix.mean()*100:.1f}% error)
2. Sheet Count: R² = {sheet_r2:.3f}, MAE = {sheet_mae:.1f} sheets ({sheet_mae/y_sheet.mean()*100:.1f}% error)
3. Coil Count:  R² = {coil_r2:.3f}, MAE = {coil_mae:.1f} coils ({coil_mae/y_coil.mean()*100:.1f}% error)

TOP 3 FEATURES:
1. {feature_importance.iloc[0]['feature']} ({feature_importance.iloc[0]['avg_importance']:.3f})
2. {feature_importance.iloc[1]['feature']} ({feature_importance.iloc[1]['avg_importance']:.3f})
3. {feature_importance.iloc[2]['feature']} ({feature_importance.iloc[2]['avg_importance']:.3f})

GRAPHS SAVED:
- helix_prediction.png
- sheet_prediction.png
- coil_prediction.png
- feature_importance.png

CONCLUSION:
This model predicts the NUMBER of secondary structure elements (individual helices, sheets, and coils)
using protein sequence and structural features. Sequence length and amino acid composition are key
predictors for element counts.
""")