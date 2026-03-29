import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Step 3: Load dataset using pandas
# change path if actual file name is iris.csv or iris (1).csv
csv_path = 'iris (1).csv'
df = pd.read_csv(csv_path)

print('===== STEP 4: Explore Dataset =====')
print('First 10 rows:')
print(df.head(10))
print('\nDataset info:')
print(df.info())
print('\nSummary statistics:')
print(df.describe())

# Step 5: Data cleaning
print('\n===== STEP 5: Missing values check =====')
print(df.isnull().sum())

if df.isnull().sum().sum() > 0:
    print('Found missing values, dropping rows with missing entries...')
    df.dropna(inplace=True)
else:
    print('No missing values found.')

# Step 6: Encode categorical data
print('\n===== STEP 6: Label encode species =====')
label_encoder = LabelEncoder()
df['species_encoded'] = label_encoder.fit_transform(df['species'])
print('Classes:', label_encoder.classes_)
print(df[['species', 'species_encoded']].head(10))

# Step 7: Split features and target
X = df.drop(columns=['species', 'species_encoded'])
y = df['species_encoded']
print('\nFeatures shape:', X.shape)
print('Target shape:', y.shape)

# Step 8: Train-test split (80% train, 20% test)
print('\n===== STEP 8: Train-test split =====')
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
print('X_train shape:', X_train.shape)
print('X_test shape :', X_test.shape)

# Step 9: Feature scaling
print('\n===== STEP 9: Feature scaling =====')
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 10: Build neural network (Keras)
print('\n===== STEP 10: Build neural network =====')
model = Sequential([
    Dense(16, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dense(12, activation='relu'),
    Dense(3, activation='softmax')
])

# Step 11: Compile model
print('\n===== STEP 11: Compile model =====')
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Step 12: Train model
print('\n===== STEP 12: Train model =====')
history = model.fit(X_train_scaled, y_train, epochs=50, batch_size=8, validation_split=0.15, verbose=1)

# Step 13: Evaluate model
print('\n===== STEP 13: Evaluate model =====')
loss, accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f'Test loss: {loss:.4f}')
print(f'Test accuracy: {accuracy:.4f}')

# Step 14: Predictions
print('\n===== STEP 14: Predictions =====')
predictions_proba = model.predict(X_test_scaled)
predictions = np.argmax(predictions_proba, axis=1)

print('First 10 predicted labels:', predictions[:10])
print('First 10 true labels     :', y_test.values[:10])

# Optional: convert back to species names
predicted_species = label_encoder.inverse_transform(predictions)
true_species = label_encoder.inverse_transform(y_test)
print('\nFirst 10 predicted species:', predicted_species[:10])
print('First 10 true species     :', true_species[:10])

print('\nDone: iris neural network end-to-end pipeline complete.')

