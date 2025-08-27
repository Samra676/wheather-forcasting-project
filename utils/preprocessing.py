import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

def load_and_preprocess(file_path):
    # Load dataset
    df = pd.read_csv(file_path)

    # Display first 10 rows
    print("First 10 rows:\n", df.head(10))
    print("Dataset shape:", df.shape)

    # Handle missing values
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
    for col in numeric_cols:
        df[col].fillna(df[col].mean(), inplace=True)
    df.fillna("missing", inplace=True)  # fill missing categorical values

    # Target column
    target_column = "Summary"
    le = LabelEncoder()
    df[target_column] = le.fit_transform(df[target_column])

    # Drop useless columns
    drop_cols = ["Formatted Date", "Daily Summary"]
    df = df.drop(columns=drop_cols, errors="ignore")

    # Encode categorical features
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        df[col] = LabelEncoder().fit_transform(df[col])

    # Features & target
    X = df.drop(target_column, axis=1)
    y = df[target_column]

    # Scale numerical features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.3, random_state=42
    )

    return X_train, X_test, y_train, y_test, le, scaler, df
