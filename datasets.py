import os
import requests
import traceback

import numpy as np
import h5py
from tqdm import tqdm
import faiss


SUPPORTED_DATASETS = ["sift",
                      "mnist",
                      "fashion-mnist",
                      "glove-25",
                      "glove-50",
                      "glove-100",
                      "glove-200",
                      "deep1b"]

DATASET_MAP = {
    "sift": "sift-128-euclidean",
    "mnist": "mnist-784-euclidean",
    "fashion-mnist": "fashion-mnist-784-euclidean",
    "glove-25": "glove-25-angular",
    "glove-50": "glove-50-angular",
    "glove-100": "glove-100-angular",
    "glove-200": "glove-200-angular",
    "deep1b": "deep-image-96-angular"
}

def random_dataset(n: int, d: int, n_queries: int, random_seed: int, k: int = 100) -> tuple[h5py.File, int]:
    """
    Creates a random dataset.
    
    :param n: Number of vectors in the train set.
    :type n: int
    :param d: Dimension of each vector.
    :type d: int
    :param n_queries: Number of vectors in the test set.
    :type n_queries: int
    :param random_seed: Random seed to use for generation
    :type random_seed: int
    :param k: How many neighbors to compute ground truth for.
    :type k: int
    :return: A h5py.File with read only, and keys "train", "test", "neighbors" and "distances".
    :rtype: h5py.File
    """
    dataset_name = f"random_n{n}_d{d}"
    file_name = get_dataset_fn(dataset_name)
    
    if not os.path.exists(file_name):
        rng = np.random.default_rng(seed=random_seed) 
        #TODO Uniform or normal distribution? 
        train = rng.random(size=(n, d))
        test = rng.random(size=(n_queries, d))

        with h5py.File(file_name, 'a') as f:
            f.create_dataset("train", data=train, shape=(n, d), dtype=np.float32)
            f.create_dataset("test", data=test, shape=(n_queries,d), dtype=np.float32)
            compute_ground_truth(f, k=k, n_queries=n_queries)

    dataset = h5py.File(file_name, "r")

    return dataset, d
    

def compute_ground_truth(dataset: h5py.File, k: int, n_queries: int = None,
                        query_batch_size: int = 1024, train_batch_size: int = 100000) -> None:
    """
    Computes exact Euclidean ground truth neighbors for the test set using FAISS IndexFlatL2.
    
    Training vectors: dataset["train"]
    Query vectors:    dataset["test"]
    
    :param dataset: The dataset as a h5py.File with reading and writing access.
    :type dataset: h5py.File
    :param k: Description
    :type k: int
    :param n_queries: How many queries of the test set to compute nearest neighbors for.
    """
    train = dataset["train"]
    test = dataset["test"]

    n_train = train.shape[0]
    n_test = test.shape[0] if n_queries is None else min(n_queries, test.shape[0])
    dimension = train.shape[1]

    if not 1 <= k <= n_train:
        raise ValueError(f"k must be between 1 and {n_train}.")

    index = faiss.IndexFlatL2(dimension)

    for start in tqdm(
        range(0, n_train, train_batch_size),
        desc="Building FAISS index",
        unit="batch",
    ):
        end = min(start + train_batch_size, n_train)

        vectors = np.ascontiguousarray(
            train[start:end], dtype=np.float32
        )

        index.add(vectors)

    #Remove possible existing ground truth information:
    if "neighbors" in dataset:
        del dataset["neighbors"]
    if "distances" in dataset:
        del dataset["distances"]

    # Create new datasets.
    neighbors = dataset.create_dataset(
        "neighbors",
        shape=(n_test, k),
        dtype=np.int64,
        chunks=(min(query_batch_size, n_test), k),
    )

    distances = dataset.create_dataset(
        "distances",
        shape=(n_test, k),
        dtype=np.float32,
        chunks=(min(query_batch_size, n_test), k),
    )
    # Compute ground truth.
    for start in tqdm(
        range(0, n_test, query_batch_size),
        desc="Computing ground truth",
        unit="batch",
    ):
        end = min(start + query_batch_size, n_test)

        queries = np.ascontiguousarray(
            test[start:end], dtype=np.float32
        )

        # FAISS returns squared Euclidean distances.
        D, I = index.search(queries, k)

        neighbors[start:end] = I
        distances[start:end] = D

    dataset.flush()

def get_dataset_fn(dataset_name: str) -> str:
    """
    Returns the full file path for a given dataset name in the data directory.
    
    Args:
        dataset_name (str): The name of the dataset.
    
    Returns:
        str: The full file path of the dataset.
    """
    if not os.path.exists("data"):
        os.mkdir("data")
    return os.path.join("data", f"{dataset_name}.hdf5")


def download(source_url: str, destination_path: str) -> bool:
    """
    Downloads a file from the provided source URL to the specified destination path
    only if the file doesn't already exist at the destination and returns True.
    Otherwise returns false
    
    Args:
        source_url (str): The URL of the file to download.
        destination_path (str): The local path where the file should be saved.
    """
    
    if not os.path.exists(destination_path):
        response = requests.get(source_url, stream=True)
        
        response.raise_for_status() # Raise HTTP error if it occurs
        
        print(f"Downloading {source_url} -> {destination_path}...")

        total_size = int(response.headers.get("content-length", 0))
        
        with open(destination_path, "wb") as file:
            with tqdm(
                total=total_size if total_size > 0 else None,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc="Downloading",
            ) as progress:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        file.write(chunk)
                        progress.update(len(chunk))
        return True
    else:
        return False
        

def get_dataset(dataset_name: str, n_queries: int = None,
                k: int = 100, recompute: bool = True) -> tuple[h5py.File, int]:
    """
    Downloads the dataset with the given name and computes ground truth labels for the test set, 
    or simply returns it if it already is downloaded.
    If recompute, ground truth neighbors will be computed for the test set
    using Euclidian distance with faiss.IndexFlatL2. Ground truth will only be computed
    on a fresh download.

    
    :param dataset: Dataset to fetch. 
    :type dataset: str
    :param n_queries: How many queries to include in the test set.
    :type n_queries: int
    :param k: How many neighbors to compute ground truth for.
    :type k: int
    :param recompute: Whether to recompute possible existing ground truth neighbors for a fresh download.
    :type recompute: bool 
    """
    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(f"{dataset_name} is not supported.")

    dataset_name = DATASET_MAP[dataset_name]
    
    hdf5_filename = get_dataset_fn(dataset_name)
    try:
        dataset_url = f"https://ann-benchmarks.com/{dataset_name}.hdf5"
        downloaded = download(dataset_url, hdf5_filename)
    except:
        raise FileNotFoundError(f"Could not download file {dataset_url}")

    if downloaded and recompute: #Only recompute on fresh download and if asked to recompute
        with h5py.File(hdf5_filename, "r+") as hdf5_file:
           compute_ground_truth(hdf5_file, k=k, n_queries=n_queries)

    dataset = h5py.File(hdf5_filename, "r")

    dimension = int(dataset.attrs["dimension"]) if "dimension" in dataset.attrs else len(dataset["train"][0])
    return dataset, dimension