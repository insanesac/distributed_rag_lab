"""One interface, three separate databases. No native Qdrant clustering."""
import httpx
import numpy as np
from .embedding import DIM

class QdrantShard:
    def __init__(self, name, url, collection):
        self.name, self.url, self.collection = name, url, collection
        self.base = f"{url}/collections/{collection}"

    def request(self, method, url, **kwargs):
        response = httpx.request(method, url, timeout=12, **kwargs)
        response.raise_for_status()
        return response.json()["result"]

    def ensure(self):
        r = httpx.get(self.base, timeout=5)
        if r.status_code == 404:
            self.request("PUT", self.base, json={"vectors":{"size":DIM,"distance":"Cosine"},
                         "optimizers_config":{"indexing_threshold":1000},"hnsw_config":{"m":16,"ef_construct":100}})
        else: r.raise_for_status()

    def put(self, points):
        self.ensure()
        self.request("PUT", self.base+"/points?wait=true", json={"points":points})

    def search(self, vector, k, exact, ef):
        self.ensure()
        return self.request("POST", self.base+"/points/query", json={"query":vector,"limit":k,
            "with_payload":True,"params":{"exact":exact,"hnsw_ef":ef}})["points"]

    def stats(self):
        self.ensure()
        r=self.request("GET",self.base)
        return {"count":self.request("POST",self.base+"/points/count",json={"exact":True})["count"],
                "indexed":r.get("indexed_vectors_count",0),"status":"online"}

class MemoryShard:
    """Exact-search teaching/test adapter; process-local and NOT a real database."""
    def __init__(self, name):
        self.name=name; self.points={}
    def put(self, points):
        self.points.update({p["id"]:p for p in points})
    def search(self, vector, k, exact, ef):
        return sorted([{"id":p["id"],"score":float(np.dot(vector,p["vector"])),"payload":p["payload"]}
                      for p in self.points.values()],key=lambda x:-x["score"])[:k]
    def stats(self):
        return {"count":len(self.points),"indexed":0,"status":"memory"}
