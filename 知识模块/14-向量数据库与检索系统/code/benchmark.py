# 知识模块/14-向量数据库与检索系统/code/benchmark.py
"""100 万向量：FLAT / HNSW / IVF-PQ 三索引的召回率与延迟对比。

前置：
1. 启动 Milvus（docker compose 或 milvus-standalone）
2. pip install pymilvus numpy
"""
import time

import numpy as np
from pymilvus import (
    Collection, CollectionSchema, DataType, FieldSchema,
    connections, utility,
)

connections.connect(alias="default", host="localhost", port="19530")

DIM = 128
N = 1_000_000          # 100 万条
QUERY_N = 100          # 100 个查询

# 随机生成测试数据（真实场景用 embedding 模型编码文档）
data = np.random.rand(N, DIM).astype("float32")
query = np.random.rand(QUERY_N, DIM).astype("float32")


def create_collection(name, index_param):
    utility.drop_collection(name)
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=DIM),
    ]
    schema = CollectionSchema(fields)
    col = Collection(name, schema)
    col.create_index("vector", index_param)
    col.load()
    return col


def benchmark(name, index_param):
    col = create_collection(name, index_param)
    # 批量写入（模拟生产：攒批写入）
    t0 = time.time()
    for i in range(0, N, 10_000):
        batch_ids = list(range(i, i + 10_000))
        batch_vecs = data[i:i + 10_000]
        col.insert([batch_ids, batch_vecs])
    col.flush()
    write_cost = time.time() - t0

    # 查询延迟
    t0 = time.time()
    for q in query:
        col.search([q], "vector", param={"metric_type": "L2"}, limit=10)
    lat = (time.time() - t0) / QUERY_N * 1000  # ms

    # 与暴力索引结果对比算召回率
    flat = create_collection(name + "_flat",
                             {"index_type": "FLAT", "metric_type": "L2"})
    for i in range(0, N, 10_000):
        flat.insert([list(range(i, i + 10_000)), data[i:i + 10_000]])
    flat.flush()

    recalls = []
    for q in query:
        approx = col.search([q], "vector",
                            param={"metric_type": "L2"}, limit=10)[0].ids
        exact = flat.search([q], "vector",
                            param={"metric_type": "L2"}, limit=10)[0].ids
        recalls.append(len(set(approx) & set(exact)) / 10)
    recall = np.mean(recalls)

    print(f"{name:10s} 写入 {write_cost:6.1f}s | 延迟 {lat:7.2f} ms | "
          f"召回率 {recall * 100:5.1f}%")
    utility.drop_collection(name)
    utility.drop_collection(name + "_flat")


if __name__ == "__main__":
    benchmark("FLAT",
              {"index_type": "FLAT", "metric_type": "L2"})
    benchmark("HNSW",
              {"index_type": "HNSW", "metric_type": "L2",
               "params": {"M": 32, "efConstruction": 200}})
    benchmark("IVF-PQ",
              {"index_type": "IVF_PQ", "metric_type": "L2",
               "params": {"nlist": 1024, "m": 16, "nbits": 8}})
