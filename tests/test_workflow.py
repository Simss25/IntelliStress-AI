import os,sys,tempfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend')); os.environ['INTELLISTRESS_STORE']=tempfile.mkdtemp(prefix='is-test-')
from fastapi.testclient import TestClient
from app.main import app
c=TestClient(app)
def get(url):
    r=c.get(url);assert r.status_code==200,r.text;return r.json()['data']
def post(url,payload={}):
    r=c.post(url,json=payload);assert r.status_code==200,r.text;return r.json()['data']
def test_workflow():
    assert get('/api/health')['status']=='online'
    bad=c.post('/api/data/preview',files={'file':('bad.csv',b'x,y\n1,2')});assert bad.status_code==422
    m=post('/api/data/sample');assert m['rows']==1125 and m['participants']==15 and 'SYNTHETIC' in m['source'];assert len(m['preview'])==10
    assert get('/api/data/status')['fingerprint']==m['fingerprint'];assert get('/api/data/quality')['score']>0;assert get('/api/analysis')['correlation']
    post('/api/train',{'folds':3});
    for _ in range(180):
        t=get('/api/train/status')
        if t['state']!='running':break
        time.sleep(.25)
    assert t['state']=='complete',t
    p=get('/api/model/performance');assert len(p['models'])==3;assert not set(p['groups']['development'])&set(p['groups']['test']);assert p['best']==max(p['models'],key=lambda x:x['macro_f1'])['name']
    vals={k:v['median'] for k,v in p['reference'].items()};r=post('/api/predict',{'values':vals});assert r['label'] in p['labels'] and set(r['local'])==set(vals);assert get('/api/model/status')['compatible'];assert c.post('/api/predict',json={'values':{}}).status_code==422
    assert post('/api/predict/what-if',{'values':vals})['label'];assert get('/api/simulator/next')['input_source'].startswith('SIMULATED');assert get('/api/baseline')['count']==0;assert get('/api/drift')['count']==0
    assert get('/api/experiments')[0]['id']==p['id'];assert post('/api/experiments/'+p['id']+'/activate')['id']==p['id'];assert c.get('/api/reports/model').content.startswith(b'%PDF');assert c.get('/api/reports/dataset?format=csv').status_code==200
    raw=(ROOT/'data'/'SYNTHETIC_DEMO.csv').read_bytes();up=c.post('/api/data/preview',files={'file':('uploaded.csv',raw)},data={'target':'label','group':'subject_id'});assert up.status_code==200,up.text;assert 'SYNTHETIC' in up.json()['data']['source']
    assert c.delete('/api/data/reset').status_code==200;assert not get('/api/model/status')['compatible'];assert c.post('/api/predict',json={'values':vals}).status_code==409
