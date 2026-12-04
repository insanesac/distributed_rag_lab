"""Local, single-user teaching API. Streams newline-delimited JSON to the browser."""
import io, json, os, threading, tempfile
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Literal
from pypdf import PdfReader
from .embedding import Embedder
from .store import QdrantShard, MemoryShard
from .lab import Lab, event, DOMAINS
from .sample import DOCS

mode=os.getenv('EMBED_MODE','hash')
urls=os.getenv('SHARD_URLS','').split(',') if os.getenv('SHARD_URLS') else []
backend='qdrant' if urls else 'memory'
shards=[QdrantShard(f'Shard {i+1}',u,f'learning_{mode}') for i,u in enumerate(urls)] if urls else [MemoryShard(f'Shard {i+1}') for i in range(3)]
state=Path(os.getenv('LAB_DIR','./data')) / f'registry-{mode}.json' if urls else Path(tempfile.mkdtemp())/'registry.json'
lab=Lab(shards,Embedder(mode),state)
lock=threading.Lock()
app=FastAPI(title='Distributed RAG Learning Lab')
static=Path(__file__).parent/'static'
app.mount('/static',StaticFiles(directory=static),name='static')
@app.get('/')
def home():return FileResponse(static/'index.html')

def stream(fn):
    def generate():
        if not lock.acquire(blocking=False):
            yield json.dumps(event('error','Another experiment is running.'))+'\n';return
        try:
            for e in fn():yield json.dumps(e,allow_nan=False)+'\n'
        except Exception as e:yield json.dumps(event('error',str(e)))+'\n'
        finally:lock.release()
    return StreamingResponse(generate(),media_type='application/x-ndjson',headers={'X-Accel-Buffering':'no','Cache-Control':'no-store'})

class Ingest(BaseModel):
    name:str='My document';text:str='';domain:Literal['engineering','finance','general']='engineering'
    size:int=Field(64,ge=8,le=224);overlap:int=Field(8,ge=0,le=100)
    dedup:bool=False;placement:Literal['domain','roundrobin']='domain';sample:bool=False

@app.post('/api/ingest')
def ingest(req:Ingest):
    if req.overlap>=req.size:raise HTTPException(400,'Overlap must be less than size')
    def work():
        if req.sample:
            total=0
            for name,(domain,text) in DOCS.items():
                for e in lab.ingest(name,[text],domain,req.size,req.overlap,req.dedup,req.placement):
                    if e['stage']=='done':total+=e['written']
                    else:yield e
            yield event('done','All six fictional sample documents processed.',written=total)
        else:
            if not req.text.strip():raise ValueError('Enter some text or load the sample dataset.')
            if len(req.text)>200000:raise ValueError('Teaching limit: 200,000 characters.')
            yield from lab.ingest(req.name,[req.text],req.domain,req.size,req.overlap,req.dedup,req.placement)
    return stream(work)

@app.post('/api/pdf')
async def pdf(file:UploadFile=File(...),domain:str=Form('general'),size:int=Form(64),overlap:int=Form(8),dedup:bool=Form(False),placement:str=Form('domain')):
    raw=await file.read(10*1024*1024+1)
    if len(raw)>10*1024*1024:raise HTTPException(400,'PDF limit: 10 MB')
    if domain not in DOMAINS or placement not in ('domain','roundrobin') or not 0<=overlap<size<=224:raise HTTPException(400,'Invalid settings')
    def work():
        reader=PdfReader(io.BytesIO(raw))
        if len(reader.pages)>100:raise ValueError('Teaching limit: 100 PDF pages per upload')
        pages=[p.extract_text() or '' for p in reader.pages]
        if sum(map(len,pages))>500000:raise ValueError('Teaching limit: 500,000 extracted characters')
        yield from lab.ingest(file.filename or 'PDF',pages,domain,size,overlap,dedup,placement)
    return stream(work)

class Search(BaseModel):
    query:str=Field(min_length=1,max_length=1000);mode:Literal['broadcast','metadata','semantic','adaptive']='broadcast'
    domain:Literal['engineering','finance','general']='engineering';n:int=Field(1,ge=1,le=3)
    k:int=Field(5,ge=1,le=30);local_k:int=Field(10,ge=1,le=50)
    exact:bool=True;ef:int=Field(64,ge=8,le=256);parallel:bool=True
    rerank:bool=True;result_dedup:bool=False;compare:bool=True
@app.post('/api/search')
def search(req:Search):return stream(lambda:lab.search(**req.model_dump()))

@app.get('/api/stats')
def stats():
    rows=[]
    for s in shards:
        try:row=s.stats()
        except Exception as e:row={'status':'unreachable','count':None,'indexed':None,'error':str(e)}
        rows.append(dict(row,name=s.name,disabled=s.name in lab.disabled,domains=sorted({p['domain'] for p in lab.registry[s.name]}),registry_count=len(lab.registry[s.name])))
    return {'backend':backend,'model':mode,'shards':rows}
@app.post('/api/outage/{index}')
def outage(index:int):
    if not 1<=index<=len(shards):raise HTTPException(400,'Invalid shard')
    name=shards[index-1].name
    if not lock.acquire(blocking=False):raise HTTPException(409,'Experiment running')
    try:
        if name in lab.disabled:lab.disabled.remove(name)
        else:lab.disabled.add(name)
        return {'disabled':name in lab.disabled}
    finally:lock.release()
