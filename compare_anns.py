import numpy as np
import faiss
import matplotlib.pyplot as plt
import datasets
import time
import argparse
import os

# Index build time (function)
def build_index(index: faiss.Index, train_set: np.ndarray, dataset_name: str) -> None:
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

    index_folder = "indices"
    os.makedirs(index_folder, exist_ok=True)
    index_file = os.path.join(index_folder, f"{type(index).__name__}_{dataset_name}.index")

    faiss.write_index(index, index_file)

    size_bytes = os.path.getsize(index_file)
    index_size = size_bytes / (1024 ** 2) # size in megabytes

    return build_time, index_size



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
        if len(gt_set & result_set) / k != 1:
            print(gt[:k], result[:k])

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

def write_results():
    """
    Function for adding the experiment parameters (dataset, length, dimension...) 
    and its results(time, recall, size, other metrics...) to a file.
    """
    raise NotImplementedError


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
        dataset, d = datasets.random_dataset(n=args.n, d=args.d, random_seed=42)
    else: 
        dataset, d = datasets.get_dataset(args.dataset, n_queries=args.n_queries, recompute=True)

    #Extract the different parts of the dataset
    ground_truth = np.asarray(dataset["neighbors"], dtype=np.int64)
    ground_truth_distances = np.asarray(dataset["distances"], dtype= np.float32)

    gt_len = ground_truth.shape[0]
    train_set = np.asarray(dataset["train"], dtype=np.float32)
    test_set = np.array(dataset["test"][:gt_len], dtype=np.float32) # Only take from the dataset as many test queries as there are ground truth labels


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

    assert ground_truth.shape == ground_truth_distances.shape, f"Ground truth {ground_truth.shape} and distandes {ground_truth_distances.shape} must have the same shape" # Question from Linus: Should this be the case?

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

    methods = [brute_force, lsh, hnsw, hnsw_sq]

    #methods = {"brute_force": brute_force,
    #           "lsh_{n_bits}bits": lsh,
    #           "hnsw_m{m}_efc{hnsw.hnsw.efConstruction}": hnsw,
    #           "hnswsq_4bit_m{m}_efc{hnsw_sq.hnsw.efConstruction}": hnsw_sq}


    k = 100

    for index in methods: #for method_name, index in methods.items():
        # Do stuff and get results
        index_file = os.path.join("indices", f"{type(index).__name__}_{args.dataset}.index")
        if not os.path.exists(index_file):
            build_time, index_size = build_index(index, train_set, args.dataset)
            print("Build time:", build_time, "Index size (mb):", index_size)
        else:
            index = faiss.read_index(index_file)
            print("Index already exists, skipping build.")
        result_indices, query_time = search(index, test_set, k=100)
        print("Search time:", query_time)
        recall = calculate_recall(ground_truth, result_indices, k=k)
        print("Recall:", recall)
        break

        #TODO write results (index, time, dataset etc...) to some file. (Valentina)
    #TODO use multithreading maybe (at least for searching) (Linus)

    #TODO save indicies in a meaningful way, and use those instead of constructing new ones. and also don't build it if it already exists(exstra arg for build_index) (Sofia)

    #TODO own ground truth: when downloading data, first remove the already given neighbors. (Linus)
    # Then when running, check if ground truth exists, otherwise, compute (think about how to save to a hdf5). Maybe also do in datasets.py
    dataset.close()



if __name__ == "__main__":
    main()