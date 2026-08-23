# 知识模块/14-向量数据库与检索系统/code/tune_hnsw.py
"""HNSW 参数扫描：efSearch 从 16→256，观察"延迟 vs 召回率"曲线。

在业务延迟上限内选择召回率最高的 efSearch 值。
"""
import time

import numpy as np
from pymilvus import (
    Collection, CollectionSchema, DataType, FieldSchema,
    connections, utility,
)

connections.connect(alias="default", host="localhost", port="19530")

DIM = 128
N = 200_000    # 扫描场景可减小数据量加速实验
QUERY_N = 50

data = np.random.rand(N, DIM).astype("float32")
query = np.random.rand(QUERY_N, DIM).astype("float32")


def create_collection(name, ef_search):
    utility.drop_collection(name)
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=DIM),
    ]
    col = Collection(name, CollectionSchema(fields))
    col.create_index("vector", {
        "index_type": "HNSW", "metric_type": "L2",
        "params": {"M": 32, "efConstruction": 200, "efSearch": ef_search},
    })
    col.load()
    col.insert([list(range(N)), data])
    col.flush()
    return col


def measure(col, ef_search):
    # 延迟
    t0 = time.time()
    for q in query:
        col.search([q], "vector",
                   param={"metric_type": "L2", "ef": ef_search}, limit=10)
    lat = (time.time() - t0) / QUERY_N * 1000

    # 召回率（以 efSearch=512 的结果近似真值）
    exact = []
    for q in query:
        r = col.search([q], "vector",
                       param={"metric_type": "L2", "ef": 512}, limit=10)[0].ids
        exact.append(set(r))
    recalls = []
    for i, q in enumerate(query):
        r = col.search([q], "vector",
                       param={"metric_type": "L2", "ef": ef_search}, limit=10)[0].ids
        recalls.append(len(set(r) & exact[i]) / 10)
    return lat, np.mean(recalls)


if __name__ == "__main__":
    for ef in [16, 32, 64, 128, 256]:
        col = create_collection(f"h_{ef}", ef)
        lat, recall = measure(col, ef)
        print(f"efSearch={ef:3d} | 延迟 {lat:6.2f}ms | 召回率 {recall * 100:.1f}%")
        utility.drop_collection(f"h_{ef}")
