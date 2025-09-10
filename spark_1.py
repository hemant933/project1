from pyspark.sql import SparkSession
from pyspark.sql.functions import col, year, month, dayofmonth, hour, count, mean
from pyspark.ml.feature import StringIndexer, MinMaxScaler, VectorAssembler
import matplotlib.pyplot as plt
import seaborn as sns

# Spark Session
spark = SparkSession.builder \
    .appName("US Accidents Analysis") \
    .getOrCreate()


class SparkDataLoader:
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.df = None

    def load_csv(self):
        try:
            self.df = spark.read.csv(self.file_path, header=True, inferSchema=True)
            print(f"Data loaded successfully with {self.df.count()} rows and {len(self.df.columns)} columns")
        except Exception as e:
            print("Error loading CSV:", e)
        return self.df


class SparkDataCleaner:
    def __init__(self, df):
        self.df = df

    def handle_nulls(self, strategy="drop"):
        try:
            if strategy == "drop":
                before = self.df.count()
                self.df = self.df.na.drop()
                after = self.df.count()
                print(f"Dropped {before - after} rows with nulls")
            elif strategy == "fill_mean":
                for col_name, dtype in self.df.dtypes:
                    if dtype in ["int", "double", "float"]:
                        mean_val = self.df.select(mean(col(col_name))).first()[0]
                        self.df = self.df.na.fill({col_name: mean_val})
                print("Filled numeric NaNs with column means")
        except Exception as e:
            print("Error handling nulls:", e)
        return self.df

    def remove_duplicates(self):
        before = self.df.count()
        self.df = self.df.dropDuplicates()
        after = self.df.count()
        print(f"Removed {before - after} duplicate rows")
        return self.df

    def convert_datetime(self, col_list):
        for c in col_list:
            try:
                self.df = self.df.withColumn(c, col(c).cast("timestamp"))
                print(f"Converted {c} to timestamp")
            except Exception as e:
                print(f"Error converting {c}:", e)
        return self.df


class SparkEDA:
    def __init__(self, df):
        self.df = df

    def basic_info(self):
        print("Schema:")
        self.df.printSchema()
        print("\nSample Data:")
        self.df.show(5)

    def describe(self):
        print("Describe numerical columns:")
        self.df.describe().show()

    def missing_values_summary(self):
        print("Missing values per column:")
        for col_name in self.df.columns:
            null_count = self.df.filter(col(col_name).isNull()).count()
            if null_count > 0:
                print(f"{col_name}: {null_count}")


class SparkTransformer:
    def __init__(self, df):
        self.df = df

    def extract_datetime_features(self, datetime_col):
        self.df = self.df.withColumn("Year", year(col(datetime_col))) \
                         .withColumn("Month", month(col(datetime_col))) \
                         .withColumn("Day", dayofmonth(col(datetime_col))) \
                         .withColumn("Hour", hour(col(datetime_col)))
        print(f"Extracted Year, Month, Day, Hour from {datetime_col}")
        return self.df

    def encode_categorical(self, col_name):
        try:
            indexer = StringIndexer(inputCol=col_name, outputCol=col_name + "_encoded")
            self.df = indexer.fit(self.df).transform(self.df)
            print(f"Encoded {col_name}")
        except Exception as e:
            print("Error encoding:", e)
        return self.df

    def scale_numeric(self, col_name):
        try:
            assembler = VectorAssembler(inputCols=[col_name], outputCol=col_name + "_vec")
            vec_df = assembler.transform(self.df)
            scaler = MinMaxScaler(inputCol=col_name + "_vec", outputCol=col_name + "_scaled")
            self.df = scaler.fit(vec_df).transform(vec_df)
            print(f"Scaled {col_name}")
        except Exception as e:
            print("Error scaling:", e)
        return self.df


class SparkGrouper:
    def __init__(self, df):
        self.df = df

    def group_by_state(self):
        result = self.df.groupBy("State").agg(count("ID").alias("AccidentCount")).orderBy(col("AccidentCount").desc())
        pdf = result.toPandas()
        plt.figure(figsize=(12, 6))
        sns.barplot(x="State", y="AccidentCount", data=pdf.head(20), palette="viridis")
        plt.title("Top 20 States by Accident Count")
        plt.xticks(rotation=45)
        plt.show()
        return result

    def group_by_city(self):
        result = self.df.groupBy("City").agg(count("ID").alias("AccidentCount")).orderBy(col("AccidentCount").desc())
        pdf = result.toPandas()
        plt.figure(figsize=(12, 6))
        sns.barplot(x="City", y="AccidentCount", data=pdf.head(20), palette="plasma")
        plt.title("Top 20 Cities by Accident Count")
        plt.xticks(rotation=45)
        plt.show()
        return result

    def group_by_year(self):
        result = self.df.groupBy("Year").agg(count("ID").alias("AccidentCount")).orderBy("Year")
        pdf = result.toPandas()
        plt.figure(figsize=(10, 5))
        sns.lineplot(x="Year", y="AccidentCount", data=pdf, marker="o", color="red")
        plt.title("Accidents Over Years")
        plt.show()
        return result

    def group_by_month(self):
        result = self.df.groupBy("Month").agg(count("ID").alias("AccidentCount")).orderBy("Month")
        pdf = result.toPandas()
        plt.figure(figsize=(10, 5))
        sns.barplot(x="Month", y="AccidentCount", data=pdf, palette="coolwarm")
        plt.title("Accidents by Month")
        plt.show()
        return result

    def group_by_hour(self):
        result = self.df.groupBy("Hour").agg(count("ID").alias("AccidentCount")).orderBy("Hour")
        pdf = result.toPandas()
        plt.figure(figsize=(10, 5))
        sns.barplot(x="Hour", y="AccidentCount", data=pdf, palette="magma")
        plt.title("Accidents by Hour of Day")
        plt.show()
        return result


if __name__ == "__main__":
    # Load data
    loader = SparkDataLoader("US_Accidents_Dec21_updated.csv")
    df = loader.load_csv()

    if df is not None:
        # Clean
        cleaner = SparkDataCleaner(df)
        df = cleaner.handle_nulls(strategy="fill_mean")
        df = cleaner.remove_duplicates()
        df = cleaner.convert_datetime(["Start_Time", "End_Time"])

        # EDA
        eda = SparkEDA(df)
        eda.basic_info()
        eda.describe()
        eda.missing_values_summary()

        # Transformations
        transformer = SparkTransformer(df)
        df = transformer.extract_datetime_features("Start_Time")
        df = transformer.encode_categorical("State")
        df = transformer.scale_numeric("Distance(mi)")

        # Groupings
        grouper = SparkGrouper(df)
        grouper.group_by_state()
        grouper.group_by_city()
        grouper.group_by_year()
        grouper.group_by_month()
        grouper.group_by_hour()
