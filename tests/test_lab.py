from app.lab import Lab
from app.embedding import Embedder
from app.store import MemoryShard

def setup(tmp_path):return Lab([MemoryShard(f'Shard {i}') for i in range(1,4)],Embedder('hash'),tmp_path/'registry.json')
def add(l,text,domain='engineering',dedup=False):return list(l.ingest('doc',[text],domain,16,2,dedup,'domain'))
def query(l,mode='broadcast',domain='engineering',**kwargs):
    opts=dict(query='atlas valve inspection',mode=mode,domain=domain,n=1,k=3,local_k=10,exact=True,ef=64,parallel=True,rerank=True,result_dedup=False,compare=True);opts.update(kwargs)
    return list(l.search(**opts))
def test_duplicates(tmp_path):
    l=setup(tmp_path); t='Atlas valve inspection occurs every 90 days.'
    assert add(l,t)[-1]['written']==1
    assert add(l,t)[-1]['written']==1
    assert add(l,t,dedup=True)[-1]['written']==0
    assert l.shards[0].stats()['count']==2
    assert len(query(l,result_dedup=True)[-1]['results'])==1

def test_routing_and_partial(tmp_path):
    l=setup(tmp_path);add(l,'Atlas valve inspection every 90 days.');add(l,'hotel travel receipt','finance');add(l,'visitor center opens at nine','general')
    a=query(l)[-1];assert a['scope']=='all shards';assert a['results'][0]['shard']=='Shard 1';assert a['baseline']['overlap']==1
    b=query(l,'metadata','finance')[-1];assert b['selected']==['Shard 2'];assert b['baseline']['overlap']<1
    c=query(l,'semantic')[-1];assert c['selected']==['Shard 1']
    l.disabled.add('Shard 1');d=query(l)[-1];assert d['scope']=='partial' and 'Shard 1' in d['failed']

def test_chunk_offsets():
    e=Embedder('hash'); chunks=e.chunks('one two three four five six seven eight nine ten',4,1)
    assert chunks[0]==('one two three four',0,4);assert chunks[1][1]==3
    assert len(e.encode(['hello'])[0])==384
