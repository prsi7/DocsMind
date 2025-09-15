import pandas as pd

def analyze_dataframe(df: pd.DataFrame) -> dict:
    """
    Perform simple mathematical analysis on numeric columns of the DataFrame.
    Returns a dictionary with column statistics.
    """
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    stats = {}
    for col in numeric_cols:
        stats[col] = {
            "mean": df[col].mean(),
            "median": df[col].median(),
            "std_dev": df[col].std(),
            "count": df[col].count(),
            "min": df[col].min(),
            "max": df[col].max()
        }
    return stats
