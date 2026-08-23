# 知识模块/14-向量数据库与检索系统/code/filter_bench.py
"""pre-filter vs post-filter 对比实验。

场景：10 万向量，每条带 year 标量（2015~2025），
查询条件 year=2025 且向量相似，比较两种过滤策略。
"""
import random
import time

import numpy as np
from pymilvus import (
    Collection, CollectionSchema, DataType, FieldSchema,
    connections, utility,
)

connections.connect(alias="default", host="localhost", port="19530")

DIM = 128
N = 100_000

years = [random.randint(2015, 2025) for _ in range(N)]
data = np.random.rand(N, DIM).astype("float32")
query = np.random.rand(1, DIM).astype("float32")


def build_col(name):
    utility.drop_collection(name)
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
        FieldSchema(name="year", dtype=DataType.INT64),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=DIM),
    ]
    col = Collection(name, CollectionSchema(fields))
    col.create_index("vector", {
        "index_type": "HNSW", "metric_type": "L2", "params": {"M": 16},
    })
    col.load()
    col.insert([list(range(N)), years, data])
    col.flush()
    return col


if __name__ == "__main__":
    col = build_col("filter_demo")
    expr = "year == 2025"

    # post-filter：先取 Top-K（加大 K 兜底），再过滤
    t0 = time.time()
    r1 = col.search([query], "vector", param={"metric_type": "L2"},
                    limit=100, output_fields=["year"])
    hits1 = [h for h in r1[0] if h.entity.get("year") == 2025]
    post_cost = (time.time() - t0) * 1000

    # pre-filter：先过滤再检索
    t0 = time.time()
    r2 = col.search([query], "vector", param={"metric_type": "L2"},
                    limit=10, expr=expr)
    pre_cost = (time.time() - t0) * 1000

    print(f"post-filter: 耗时 {post_cost:6.2f}ms, 过滤后剩 {len(hits1)} 条, "
          f"Top-10 不足时精度下降")
    print(f"pre-filter : 耗时 {pre_cost:6.2f}ms, 直接返回 {len(r2[0])} 条")
    utility.drop_collection("filter_demo")
