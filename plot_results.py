import pandas as pd
import matplotlib.pyplot as plt
import os


def process_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Processes dataframe `df` filling missing build time values
    and calculating averages for otherwise duplicate rows.
    
    :param df: Dataframe to process
    :type df: pd.DataFrame
    :return: Processed dataframe with only one row per method and dataset.
    :rtype: DataFrame
    """
    df = df.drop("average_query_time_ms", axis=1) 

    # Get build_time in all rows
    base_columns = ["dataset", "n_train", "dimension", "n_queries", "algorithm"]
    
    # Group by, get first build_time and index_size and average out search_time across runs.
    df_base = df.groupby(base_columns, as_index=False).agg(
        build_time_seconds=("build_time_seconds", "first"),
        index_size_mb=("index_size_mb", "first"),
        search_time_seconds_avg=("search_time_seconds", "mean")
    )

    # Average recall across runs for each k
    df_recall = df.groupby(base_columns + ["recall_k"], as_index=False).agg(
        recall_avg=("recall", "mean"))


    # Pivot recall@k into columns
    df_recall = df_recall.pivot(
        index=base_columns,
        columns="recall_k",
        values="recall_avg"
    ).reset_index()

    # Rename recall columns
    df_recall = df_recall.rename(columns={
        1: "recall@1_avg",
        10: "recall@10_avg",
        100: "recall@100_avg"
    })
    
    df_recall.columns.name = None

    # Combine everything
    df_result = df_base.merge(df_recall, on=base_columns)
    

    return df_result

def benchmark_table(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    
    df_filtered = df[df["dataset"] == dataset]
    columns = ["algorithm", "build_time_seconds", "index_size_mb", 
               "QPS", "recall@1_avg", "recall@10_avg", "recall@100_avg"]
    return df_filtered[columns]

if __name__ == "__main__":
    results_file = os.path.join("results", "results.csv")
    df = pd.read_csv(results_file)
    df = process_df(df)
    df["QPS"] = df["n_queries"] / df["search_time_seconds_avg"]
    
    # Write latex benchmark tables for non-random datasets
    datasets = ["sift", "mnist", "fashion-mnist", "glove-25", "glove-50", "glove-100", "glove-200", "deep1b"]
    table_folder = os.path.join("results", "benchmark_tables")
    if not os.path.exists(table_folder):
        os.makedirs(table_folder)

    for dataset in datasets:
        latex = benchmark_table(df, dataset=dataset).to_latex(index=False, escape=True, float_format="%.3f",
                                                              caption=f"Benchmark for {dataset}", 
                                                              label=f"benchmark_{dataset}")
        with open(os.path.join(table_folder, f"{dataset}_benchmark.txt"), 
                  mode="w", encoding="utf-8") as writer:
            writer.write(latex)

    #Scalability plot with random datasets:
    # n vs time (build and search)

    #Dimensionaliy plot with glove
    # n vs time (build and search)
    
    # Save processed csv file
    output_file = os.path.join("results", "results_processed.csv")
    df.to_csv(output_file, index=False)

