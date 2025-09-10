# ============================================
# 🔧 Setup
# ============================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid", palette="muted", font_scale=1.1)
%matplotlib inline


# ============================================
# 📂 Data Loader
# ============================================
class DataLoader:
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.df = None

    def load_csv(self):
        try:
            self.df = pd.read_csv(self.file_path)
            print(f"✅ Data loaded successfully with shape {self.df.shape}")
        except Exception as e:
            print("❌ Error loading CSV:", e)
        return self.df


# ============================================
# 🧹 Data Cleaner
# ============================================
class DataCleaner:
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def handle_nulls(self, strategy="drop"):
        try:
            if strategy == "drop":
                before = self.df.shape[0]
                self.df = self.df.dropna()
                after = self.df.shape[0]
                print(f"✅ Dropped {before - after} rows with nulls")
            elif strategy == "fill_mean":
                self.df = self.df.fillna(self.df.mean(numeric_only=True))
                print("✅ Filled numeric NaNs with column means")
            elif strategy == "fill_ffill":
                self.df = self.df.fillna(method="ffill").fillna(method="bfill")
                print("✅ Filled NaNs with forward/backward fill")
        except Exception as e:
            print("❌ Error handling nulls:", e)
        return self.df

    def remove_duplicates(self):
        before = self.df.shape[0]
        self.df = self.df.drop_duplicates()
        after = self.df.shape[0]
        print(f"✅ Removed {before - after} duplicate rows")
        return self.df

    def convert_datetime(self, col_list):
        for col in col_list:
            try:
                self.df[col] = pd.to_datetime(self.df[col], errors="coerce")
                print(f"✅ Converted {col} to datetime")
            except Exception as e:
                print(f"❌ Error converting {col}:", e)
        return self.df


# ============================================
# 🔍 Data EDA
# ============================================
class DataEDA:
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def basic_info(self):
        print("📊 Dataset Info:")
        print(self.df.info())
        print("\n🔎 Describe:")
        print(self.df.describe(include="all").T)

    def missing_values_summary(self):
        nulls = self.df.isnull().sum()
        print("🚨 Missing Values:")
        print(nulls[nulls > 0].sort_values(ascending=False))

    def plot_correlation(self):
        plt.figure(figsize=(10, 6))
        sns.heatmap(self.df.corr(numeric_only=True), annot=False, cmap="coolwarm")
        plt.title("Correlation Heatmap")
        plt.show()

    def plot_distribution(self, col):
        plt.figure(figsize=(8, 5))
        sns.histplot(self.df[col].dropna(), kde=True, bins=30, color="blue")
        plt.title(f"Distribution of {col}")
        plt.show()

    def plot_boxplot(self, col):
        plt.figure(figsize=(8, 5))
        sns.boxplot(x=self.df[col], color="orange")
        plt.title(f"Boxplot of {col}")
        plt.show()

    def top_categories_plot(self, col, top_n=10):
        plt.figure(figsize=(10, 6))
        top_cats = self.df[col].value_counts().head(top_n)
        sns.barplot(x=top_cats.index, y=top_cats.values, palette="viridis")
        plt.title(f"Top {top_n} categories in {col}")
        plt.xticks(rotation=45)
        plt.show()


# ============================================
# 🔄 Data Transformer
# ============================================
class DataTransformer:
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def extract_datetime_features(self, datetime_col):
        try:
            self.df["Year"] = self.df[datetime_col].dt.year
            self.df["Month"] = self.df[datetime_col].dt.month
            self.df["Day"] = self.df[datetime_col].dt.day
            self.df["Hour"] = self.df[datetime_col].dt.hour
            print(f"✅ Extracted Year, Month, Day, Hour from {datetime_col}")
        except Exception as e:
            print("❌ Error extracting datetime features:", e)
        return self.df

    def encode_categorical(self, col):
        try:
            self.df[col + "_encoded"] = self.df[col].astype("category").cat.codes
            print(f"✅ Encoded {col} as {col}_encoded")
        except Exception as e:
            print("❌ Error encoding:", e)
        return self.df

    def scale_numeric(self, col):
        try:
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler()
            self.df[col + "_scaled"] = scaler.fit_transform(self.df[[col]])
            print(f"✅ Scaled {col} into {col}_scaled")
        except Exception as e:
            print("❌ Error scaling:", e)
        return self.df


# ============================================
# 🚀 Example Usage
# ============================================
# Load data
loader = DataLoader("data/US_Accidents_Dec21_updated.csv")  # change file if needed
df = loader.load_csv()

# Clean data
cleaner = DataCleaner(df)
df = cleaner.handle_nulls(strategy="fill_ffill")
df = cleaner.remove_duplicates()
df = cleaner.convert_datetime(["Start_Time", "End_Time"])

# EDA
eda = DataEDA(df)
eda.basic_info()
eda.missing_values_summary()
eda.plot_correlation()
eda.plot_distribution("Distance(mi)")
eda.plot_boxplot("Temperature(F)")
eda.top_categories_plot("State", top_n=10)

# Transformations
transformer = DataTransformer(df)
df = transformer.extract_datetime_features("Start_Time")
df = transformer.encode_categorical("State")
df = transformer.scale_numeric("Distance(mi)")

print("✅ Final dataframe shape:", df.shape)
df.head()
