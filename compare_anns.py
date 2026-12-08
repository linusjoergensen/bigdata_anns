import numpy as np
import faiss
import matplotlib.pyplot as plt
import datasets
import time
import argparse
import os
import csv
import json


# Index build time (function)
def build_index(index: faiss.Index, train_set: np.ndarray, dataset_name: str, index_name: str) -> None:
    """
    Builds an index using index on the train dataset and times it + the size of it.
    Returns an index, the time it took to build it and the size of the index in bytes.
    
    :param index: the method to build the index with (e.g. faiss.IndexFlatL2(d))
    :type index: faiss.Index
    :param train_set: the training dataset to build the index on
    :type train_set: np.ndarray[np.float32]
    :param dataset_name: the name of the dataset
    :type dataset_name: str
    """
    start = time.perf_counter()

    if not index.is_trained:
        index.train(train_set)
    index.add(train_set)

    build_time = time.perf_counter() - start

    index_file = get_index_fn(index_name, dataset_name)

    faiss.write_index(index, index_file)

    size_bytes = os.path.getsize(index_file)
    index_size = size_bytes / (1024 ** 2) # size in megabytes

    return build_time, index_size

# --------------------------------------------------
# SEARCH
# --------------------------------------------------

# Query time ()
def search(index: faiss.Index, queries: np.ndarray, k: int) -> tuple[np.ndarray, int]:
    """
    Should find the k nearest neighbors to the `queries` using the `index`.
    Should time it and return the indices of the k nearest neighbors.
    
    :param index: Index to search in.
    :type index: faiss.Index
    :param queries: Queries to find nearest neighbors to of shape (number_of_queries, dimension).
    :type queries: np.ndarray[np.float32]
    :param k: How many nearest neighbors to find.
    :type k: int
    :return: Aa array with shape (number_of_queries, k) with the indices of nearest neighbors and time in seconds. 
    :rtype: tuple[ndarray[_AnyShape, dtype[Any]], int]
    """
    start = time.perf_counter()
    distances, indices = index.search(queries, k)

    search_time = time.perf_counter() - start

    return indices, search_time

# --------------------------------------------------
# RECALL CALCULATION
# --------------------------------------------------    

# Quality / 
def calculate_recall(ground_truth: np.ndarray, approx_results: np.ndarray, k: int) -> np.float64:
    """
    Calculates the recall@k for the results of a ANNS algorithm (approx_results) against the ground truth.
    
    :param ground_truth: Indices of ground truth neighbors. Should be of at least length k
    :type ground_truth: np.ndarray
    :param approx_results: Indices of nearest neighbors found by an approximate method. Should be of at least length k
    :type approx_results: np.ndarray
    :param k: K to meassure recall at
    :type k: int
    :return: Average recall
    :rtype: float64
    """
    assert ground_truth.shape == approx_results.shape, "Ground truth and results labels should have same shape"
    recalls = []

    for gt, result in zip(ground_truth, approx_results):
        gt_set = set(gt[:k])
        result_set = set(result[:k])

        recalls.append(len(gt_set & result_set) / k)
        # if len(gt_set & result_set) / k != 1:
        #     print(gt[:k], result[:k])

    return np.mean(recalls)
    


def plot():
    """
    Plot some stuff. 

    Algorithm comparisons:
    Recall vs time (query and build time) (for each method)
    Recall vs index size (for each method)
    
    Scalability:
    Dataset size (or dimension) vs time (query and build time) / or size of index.

    """
    raise NotImplementedError
    #Maybe have all plotting in a different file? If we need to read all of our results from a file

def write_results(dataset_name: str,
    n_train: int,
    n_queries: int,
    dimension: int,
    algorithm: str,
    recall_results: dict,
    build_time: float,
    search_time: float,
    index_size: float,
    parameters: dict,
    person: str,
    run_id: str) -> bool:
    """
    Saves benchmark results to a CSV file.

    Returns:
        bool: True if all expected results were saved and verified.
    """
    # Create the results directory next to this Python file
    results_folder = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "results"
    )

   # Create a separate CSV file for each team member
    results_file = os.path.join(
        results_folder,
        f"results.csv"
    )

   # Define the CSV column names
    fieldnames = [
        "run_id",
        "person",
        "dataset",
        "n_train",
        "n_queries",
        "dimension",
        "algorithm",
        "recall_k",
        "recall",
        "build_time_seconds",
        "search_time_seconds",
        "average_query_time_ms",
        "index_size_mb",
        "parameters"
    ]

    try:

        # Create the results directory if necessary
        os.makedirs(results_folder, exist_ok=True)

        # Check whether the file already exists
        file_exists = os.path.exists(results_file)

        # Check whether an existing file has the expected columns
        if file_exists and os.path.getsize(results_file) > 0:

            with open(
                results_file,
                "r",
                newline="",
                encoding="utf-8"
            ) as file:

                existing_header = next(csv.reader(file), [])

            if existing_header != fieldnames:
                raise ValueError(
                    "The existing CSV file has a different structure. "
                    "Please rename or back up the old file."
                )

        # Calculate the average search time per query in milliseconds
        average_query_time_ms = (
            search_time / n_queries * 1000
            if n_queries > 0 else 0.0
        )

        # Prepare the result rows
        rows = []

        for recall_k, recall in recall_results.items():

            rows.append({
                "run_id": run_id,
                "person": person,
                "dataset": dataset_name,
                "n_train": n_train,
                "n_queries": n_queries,
                "dimension": dimension,
                "algorithm": algorithm,
                "recall_k": recall_k,
                "recall": recall,
                "build_time_seconds": build_time,
                "search_time_seconds": search_time,
                "average_query_time_ms": average_query_time_ms,
                "index_size_mb": index_size,
                "parameters": json.dumps(parameters)
            })

        if not rows:
            raise ValueError("No result rows were provided.")

        # Append the results to the CSV file
        with open(
            results_file,
            mode="a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            # Write the header only when creating a new file
            if not file_exists or os.path.getsize(results_file) == 0:
                writer.writeheader()

            # Write all result rows
            writer.writerows(rows)

            # Make sure buffered data is written to disk
            file.flush()
            os.fsync(file.fileno())

        print(f"\n[INFO] Results written to: {results_file}")

        # Verify that the expected rows were saved
        with open(
            results_file,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)

            saved_rows = [
                row for row in reader
                if row["run_id"] == run_id
                and row["algorithm"] == algorithm
            ]

        # Check which recall values were saved
        expected_recall_values = {
            str(k) for k in recall_results.keys()
        }

        saved_recall_values = {
            row["recall_k"] for row in saved_rows
        }

        missing_values = (
            expected_recall_values - saved_recall_values
        )

        # Check whether all expected recall values were saved
        if missing_values:

            print(
                f"[WARNING] Missing recall values: {missing_values}"
            )

            print(
                f"[WARNING] Verified {len(saved_recall_values)} "
                f"of {len(expected_recall_values)} values."
            )

            return False

        print(
            f"[SUCCESS] Verified {len(saved_rows)} result rows "
            f"for {algorithm}."
        )

        return True

    except Exception as error:

        # Report the error without stopping the benchmark
        print(f"\n[ERROR] Could not save results for {algorithm}.")
        print(f"[ERROR] Reason: {error}")
        print("[WARNING] The benchmark will continue.")

        return False

def get_index_fn(index_name: str, dataset_name: str) -> str:
    """
    Docstring for get_index_fn
    
    :param index_name: Description
    :type index_name: str
    :return: Description
    :rtype: str
    """
    if not os.path.exists("indices"):
            os.mkdir("indices")
    return os.path.join("indices", f"{index_name}_{dataset_name}.index")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="fashion-mnist",
                        choices=datasets.SUPPORTED_DATASETS + ["random"])
    parser.add_argument("--n", type=int) # Number of vectors if random dataset
    parser.add_argument("--d", type=int) # Dimension of vectors if random dataset
    parser.add_argument("--n_queries", type=int, default=1000) #Control of n_queries to compute ground truth for. Lower = faster.
    args = parser.parse_args()



    #Load dataset
    if args.dataset == "random":
        assert args.n and args.d, "Length (--n) and dimension (--d) of dataset should be given when random dataset is chosen"
        dataset, d = datasets.random_dataset(n=args.n, d=args.d, n_queries=args.n_queries, random_seed=42)
    else: 
        dataset, d = datasets.get_dataset(args.dataset, n_queries=args.n_queries, recompute=True)

    #Extract the different parts of the dataset
    ground_truth = np.asarray(dataset["neighbors"], dtype=np.int64)
    ground_truth_distances = np.asarray(dataset["distances"], dtype= np.float32)

    gt_len = ground_truth.shape[0]
    train_set = np.asarray(dataset["train"], dtype=np.float32)
    test_set = np.array(dataset["test"][:gt_len], dtype=np.float32) # Only take from the dataset as many test queries as there are ground truth labels
    
    dataset.close() # close the hdf5 file

    #Make arrays contiguous in memory
    train_set = np.ascontiguousarray(train_set)
    test_set = np.ascontiguousarray(test_set)

    print("Dataset was successfully loaded!")

    print("Dimensionality: ", d)
    print("Train set shape: ", train_set.shape)
    print("Test set shape: ", test_set.shape)
    print("Ground truth shape: ", ground_truth.shape)

    #Checks
    assert train_set.ndim == 2, "Train set must be 2-dimensional"
    assert test_set.ndim == 2, "Test set must be 2-dimensional"

    assert train_set.shape[1] == d, "Wrong train dimensionality"
    assert test_set.shape[1] == d, "Wrong train dimensionality"

    assert train_set.shape[1] == test_set.shape[1], "Train and test dimensions differ"

    assert len(test_set) == len(ground_truth), f"Number of queries {len(test_set)} and ground truth {len(ground_truth)} entries differ"

    assert ground_truth.shape == ground_truth_distances.shape, f"Ground truth {ground_truth.shape} and distandes {ground_truth_distances.shape} must have the same shape"

    print("All checks passed")

    # dataset has keys: distances, neighbors, test, train


    # Brute-force:
    brute_force = faiss.IndexFlatL2(d)
    
    # IndexLSH
    n_bits = 2 * d
    lsh = faiss.IndexLSH (d, n_bits)
    
    
    # IndexHNSWFlat
    m = 20 
    hnsw = faiss.IndexHNSWFlat(d, m)
    hnsw.hnsw.efConstruction = 40 # Change this to something meaningful
    hnsw.hnsw.efSearch = 16 # Change this to something meaningful

    # IndexHNSWSQ
    qtype = faiss.ScalarQuantizer.QT_4bit # Can be different amount of bits
    hnsw_sq = faiss.IndexHNSWSQ(d, qtype, m)
    hnsw_sq.hnsw.efConstruction = 40 # Change this to something meaningful
    hnsw_sq.hnsw.efSearch = 16 # Change this to something meaningful

    #methods = [brute_force, lsh, hnsw, hnsw_sq]

    methods = {f"brute_force": brute_force,
              f"lsh_{n_bits}bits": lsh,
              f"hnsw_m{m}_efc{hnsw.hnsw.efConstruction}": hnsw,
              f"hnswsq_4bit_m{m}_efc{hnsw_sq.hnsw.efConstruction}": hnsw_sq}

    k = 100
    recall_ks = [1, 10, 100]

    for method_name, index in methods.items():
        # Do stuff and get results
        print(f"---{index}---")
        index_file = get_index_fn(method_name, args.dataset)
        if not os.path.exists(index_file):
            build_time, index_size = build_index(index, train_set, args.dataset, method_name)
            print(f"Build time: {build_time:.4f} seconds") 
            print(f"Index size: {index_size:.2f} mb")
        else:
            index = faiss.read_index(index_file)
            print("Index already exists, skipping build.")
            build_time = None 
            index_size = os.path.getsize(index_file) / (1024 ** 2)
        result_indices, query_time = search(index, test_set, k=k)
        print(f"Search time: {query_time:.4f} seconds")
        recalls = {}
        for recall_k in recall_ks:
            recall = calculate_recall(ground_truth, result_indices, k=recall_k)
            recalls[recall_k] = recall
            print(f"Recall@{recall_k}: {recall:.2f}")
    

        write_results(args.dataset, train_set.shape[0], test_set.shape[0], d, method_name, recalls, build_time, query_time, index_size, {}, "Linus", "0")
        #TODO write results (index, time, dataset etc...) to some file. (Valentina)
    #TODO use multithreading maybe (at least for searching) (Linus)

    #TODO save indicies in a meaningful way, and use those instead of constructing new ones. and also don't build it if it already exists(exstra arg for build_index) (Sofia)



if __name__ == "__main__":
    main()