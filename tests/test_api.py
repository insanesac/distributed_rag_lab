"""End-to-end API smoke test using the explicit in-memory teaching adapter."""
import json
from fastapi.testclient import TestClient
from app.main import app

def test_sample_workshop():
    c=TestClient(app)
    assert c.get('/').status_code == 200
    assert c.get('/api/stats').json()['backend']=='memory'
    def events(response):
        assert response.status_code==200
        rows=[json.loads(x) for x in response.text.splitlines()]
        assert rows[-1]['stage']=='done',rows[-1]
        return rows
    ingest=events(c.post('/api/ingest',json={'sample':True,'size':32,'overlap':4}))
    assert ingest[-1]['written']==10
    assert {'extract','chunk','dedup','embed','store'} <= {r['stage'] for r in ingest}
    search=events(c.post('/api/search',json={'query':'How often is the Atlas valve inspected?'}))
    assert '90 days' in search[-1]['results'][0]['payload']['text']
    assert {'query','route','search','merge','rerank'} <= {r['stage'] for r in search}
    assert search[-1]['baseline']['overlap']==1
