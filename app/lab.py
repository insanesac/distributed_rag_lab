"""Ingest -> route -> search -> merge -> rerank. Every yield is a real completed event."""
import hashlib, json, time, uuid
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from .embedding import words, DIM

DOMAINS = ["engineering", "finance", "general"]

def event(stage, explanation, **data):
    return {"stage":stage,"explanation":explanation, **data}

def fingerprint(text):
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()

class Lab:
    def __init__(self, shards, embedder, state_path):
        self.shards=shards; self.embedder=embedder; self.path=Path(state_path)
        self.registry=json.loads(self.path.read_text()) if self.path.exists() else {s.name:[] for s in shards}
        for s in shards: self.registry.setdefault(s.name,[])
        self.disabled=set()  # Simulated outage is explicit, not a fabricated network failure.

    def save(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        temp=self.path.with_suffix('.tmp');temp.write_text(json.dumps(self.registry));temp.replace(self.path)

    def ingest(self, name, pages, domain, size, overlap, dedup, placement):
        yield event("extract", "Read actual page text. Empty/scanned pages require OCR (not included).", document=name,
                    pages=len(pages), empty_pages=sum(not t.strip() for t in pages), preview=pages[0][:250] if pages else "")
        candidates=[]
        for page,text in enumerate(pages,1):
            for piece,start,end in self.embedder.chunks(text,size,overlap):
                candidates.append({"text":piece,"page":page,"start":start,"end":end,"hash":fingerprint(piece),"document":name,"domain":domain})
        yield event("chunk", "Split page text into bounded spans. Overlap repeats boundary text; each chunk is a search unit.",
                    count=len(candidates),chunks=candidates[:12],unit="model tokens" if self.embedder.mode=="minilm" else "whitespace spans")
        seen={p["hash"] for rows in self.registry.values() for p in rows}
        accepted=[];skipped=0;duplicates=0
        for p in candidates:
            if p['hash'] in seen:
                duplicates+=1
                if dedup: skipped+=1;continue
            seen.add(p['hash']);accepted.append(p)
        yield event("dedup", "Exact normalized-text fingerprints detect repeated chunks. OFF retains them with distinct IDs; ON skips matching content (single-user lab only).",
                    enabled=dedup,duplicates=duplicates,skipped=skipped,accepted=len(accepted))
        if not accepted:
            yield event("done","No new chunks to write.",written=0);return
        total=0
        for offset in range(0,len(accepted),32):
            batch=accepted[offset:offset+32]; t=time.perf_counter()
            vecs=self.embedder.encode([p['text'] for p in batch])
            yield event("embed","A CPU model maps each chunk to 384 numeric values. Only a small preview is shown.",
                        count=len(batch),dimensions=DIM,vector=vecs[0][:12],ms=round((time.perf_counter()-t)*1000,2),model=self.embedder.mode)
            groups={s.name:[] for s in self.shards}
            for i,(p,v) in enumerate(zip(batch,vecs)):
                # Domain placement is predictable; round-robin balances a small batch.
                index=DOMAINS.index(domain)%len(self.shards) if placement=='domain' else (sum(len(x) for x in self.registry.values())+i)%len(self.shards)
                shard=self.shards[index];pid=str(uuid.uuid4())
                groups[shard.name].append({"id":pid,"vector":v,"payload":p})
            for shard in self.shards:
                points=groups[shard.name]
                if not points: continue
                if shard.name in self.disabled: raise RuntimeError(f"{shard.name} is disabled. Earlier confirmed writes remain.")
                t=time.perf_counter();shard.put(points)
                # Registry is updated only after the DB acknowledges the write.
                self.registry[shard.name].extend({"id":p['id'],"hash":p['payload']['hash'],"domain":domain,"vector":p['vector']} for p in points);self.save();total+=len(points)
                yield event("store","Database acknowledged the batch. The independent routing registry records where its vectors live.",
                            shard=shard.name,count=len(points),total=len(self.registry[shard.name]),ids=[p['id'] for p in points[:3]],ms=round((time.perf_counter()-t)*1000,2))
        yield event("done","Ingestion finished. Try the same document again with deduplication on or off.",written=total)

    def routing(self, vector, mode, domain, n):
        scores=[]
        for s in self.shards:
            rows=self.registry[s.name]
            # Max representative similarity, not a magic prediction. A large registry needs a compact index.
            reps=[p['vector'] for p in rows[:64]]
            score=max((float(np.dot(vector,v)) for v in reps),default=-1.0)
            scores.append({"shard":s.name,"score":round(score,4),"domains":sorted({p['domain'] for p in rows}),"count":len(rows)})
        if mode=='broadcast': selected=[s.name for s in self.shards]
        elif mode=='metadata': selected=[r['shard'] for r in scores if domain in r['domains']]
        else: selected=[r['shard'] for r in sorted(scores,key=lambda r:-r['score'])[:n]]
        return selected,scores

    def search(self, query, mode, domain, n, k, local_k, exact, ef, parallel, rerank, result_dedup, compare):
        begin=time.perf_counter();v=self.embedder.encode([query])[0]
        yield event("query","Embed the question once in the same vector space as the documents.",query=query,vector=v[:12])
        selected,scores=self.routing(v,mode,domain,n)
        yield event("route","The coordinator reads its registry, chooses databases, and exposes why each was selected.",selected=selected,routing=scores,mode=mode)
        hits=[];errors=[];timings={}
        def run(s):
            t=time.perf_counter()
            try:
                if s.name in self.disabled: raise RuntimeError('Simulated outage')
                out=s.search(v,local_k,exact,ef)
                return s.name,[dict(x,shard=s.name) for x in out],round((time.perf_counter()-t)*1000,2),None
            except Exception as exc: return s.name,[],round((time.perf_counter()-t)*1000,2),str(exc)
        def batch(names):
            targets=[s for s in self.shards if s.name in names]
            if parallel:
                with ThreadPoolExecutor(max_workers=max(1,len(targets))) as pool:
                    for f in as_completed([pool.submit(run,s) for s in targets]): yield f.result()
            else:
                for s in targets: yield run(s)
        t=time.perf_counter()
        for name,out,ms,err in batch(selected):
            hits.extend(out);timings[name]=ms
            if err: errors.append(name)
            yield event("search","A shard returned its local nearest neighbors." if not err else "A shard failed. Its results are missing, not silently treated as complete.",shard=name,count=len(out),ms=ms,error=err,results=out[:4])
        if mode=='adaptive' and (len(hits)<k or max((h['score'] for h in hits),default=-1)<0.35):
            extra=[s.name for s in self.shards if s.name not in selected];selected+=extra
            yield event("route","Teaching heuristic: expand the search because too few candidates or low similarity were observed. This is not proof of evidence sufficiency.",selected=selected,routing=scores,mode=mode)
            for name,out,ms,err in batch(extra):
                hits.extend(out);timings[name]=ms
                if err:errors.append(name)
                yield event("search","Expanded search returned local candidates.",shard=name,count=len(out),ms=ms,error=err,results=out[:4])
        search_ms=round((time.perf_counter()-t)*1000,2)
        ranked=sorted(hits,key=lambda h:-h['score']);before=ranked[:k]
        yield event("merge","Merge comparable cosine scores across databases into a global candidate list.",count=len(ranked),results=before,search_ms=search_ms)
        if result_dedup:
            seen=set();ranked=[h for h in ranked if not (h['payload']['hash'] in seen or seen.add(h['payload']['hash']))]
        if rerank:
            q=set(words(query))
            # A readable keyword-coverage reranker, deliberately not a cross-encoder.
            ranked=[dict(h,rerank_score=0.7*h['score']+0.3*len(q&set(words(h['payload']['text'])))/max(1,len(q))) for h in ranked]
            ranked.sort(key=lambda h:-h['rerank_score'])
        result=ranked[:k]
        yield event("rerank","Optional teaching reranker combines cosine score and query-word coverage. It can change ordering; it does not invent new candidates.",enabled=rerank,result_dedup=result_dedup,results=result,before=before)
        elapsed=round((time.perf_counter()-begin)*1000,2)
        baseline=None
        if compare:
            ref=[];ref_errors=[]
            for name,out,ms,err in batch([s.name for s in self.shards]):
                ref.extend(out)
                if err:ref_errors.append(name)
            ref=sorted(ref,key=lambda h:-h['score'])[:k]; ids={h['id'] for h in ref}
            baseline={"overlap":len(ids&{h['id'] for h in before})/len(ids) if ids else None,"reference_count":len(ids),"failed":ref_errors}
        yield event("done","Compare the selected search against broadcast. A missing shard or selective routing can miss relevant passages.",results=result,
                    selected=selected,failed=errors,scope="partial" if errors else ("all shards" if len(selected)==len(self.shards) else "selected shards only"),search_ms=search_ms,wall_ms=elapsed,baseline=baseline,timings=timings)
