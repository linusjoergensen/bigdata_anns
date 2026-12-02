import numpy as np
import faiss
import matplotlib.pyplot as plt
import datasets


# Index build time (function)
def build_index(algo, train_set, hyperparams):
    """
    Builds an index using algo on the train dataset and times it + the size of it.
    Returns an index...
    
    :param algo: Description
    :param train_set: Description
    """
    raise NotImplementedError
    #TODO Sofia



# Query time ()
def query(index, queries, search_points, k):
    """
    Should find the nearest neighbors to the `queries` in `search_points` using the `index`.
    Should time it and return the k nearest neighbors.
    
    :param index: Description
    :param queries: Description
    :param search_points: Description
    """
    raise NotImplementedError

# Quality / 
def calculate_recall(ground_truth, approx_results, k):
    """
    Calculates the recall@k for the results of a ANNS algorithm (approx_results) against the ground truth.
    
    :param ground_truth: Description
    :param approx: Description
    :param k: Description
    """
    raise NotImplementedError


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


def main():

    #TODO add a parser thingy for dataset flags and other parameters maybe (Linus)
    # will have args.dataset with the dataset name

    #TODO setup dataset properly (define train set, test set etc...) (Valentina)
    #Load dataset
    dataset, d = datasets.get_dataset("fashion-mnist-784-euclidean")

    #Extract the different parts of the dataset
    train_set = np.asarray(dataset["train"], dtype=np.float32)
    test_set = np.array(dataset["test"], dtype=np.float32)

    ground_truth = np.asarray(dataset["neighbors"], dtype=np.int64)
    ground_truth_distances = np.asarray(dataset["test"], dtype= np.float32)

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

    assert len(test_set) == len(ground_truth), "Number of queries and ground truth entries differ"

    assert ground_truth.shape == ground_truth_distances.shape, "Ground truth and distandes must have the same shape" # Question from Linus: Should this be the case?

    print("All checks passed")

    # dataset has keys: distances, neighbors, test, train


    print("Dimensionality", d)
    print(type(dataset["test"]))
    print(dataset["neighbors"][0])
    print(dataset["distances"])
    print(dataset["distances"][0])
    for x in dataset:
        print(x)   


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

    methods = [lsh, hnsw, hnsw_sq]

    for method in methods:
        # Do stuff and get results
        index, build_time = build_index(method, ...)
        result, query_time = query(index, ...)
        recall = calculate_recall()

        #TODO write results (index, time, dataset etc...) to some file.



if __name__ == "__main__":
    main()