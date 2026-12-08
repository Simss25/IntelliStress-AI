from pathlib import Path
import json, logging, threading, uuid, sqlite3, io, os, datetime, asyncio
import joblib, numpy as np, pandas as pd
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from .preprocessing import parse, analysis, MAX_BYTES
from .training import train
from .prediction import predict
ROOT=Path(__file__).resolve().parents[2]; STORE=Path(os.getenv('INTELLISTRESS_STORE',str(ROOT/'backend'/'data'))); STORE.mkdir(parents=True,exist_ok=True); MODELS=STORE/'models'; MODELS.mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO); log=logging.getLogger('intellistress'); lock=threading.RLock(); job={'state':'idle','stage':'Ready'}
app=FastAPI(title='IntelliStress AI',version='1.0.0'); FRONTEND_ORIGINS=['http://127.0.0.1:5500','http://localhost:5500']
RENDER_ORIGIN_REGEX=r'https://[a-zA-Z0-9-]+\\.onrender\\.com'
app.add_middleware(CORSMiddleware,allow_origins=FRONTEND_ORIGINS,allow_origin_regex=RENDER_ORIGIN_REGEX,allow_methods=['*'],allow_headers=['*'])
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(p,v):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,allow_nan=False));tmp.replace(p)
def read(p,default=None): return json.loads(p.read_text()) if p.exists() else default
def db():
    c=sqlite3.connect(STORE/'history.sqlite3'); c.execute('CREATE TABLE IF NOT EXISTS records (id INTEGER PRIMARY KEY, kind TEXT, created TEXT, payload TEXT)');return c
def record(kind,payload):
    with db() as c:c.execute('INSERT INTO records(kind,created,payload) VALUES(?,?,?)',(kind,now(),json.dumps(payload,allow_nan=False)))
def history(kind,limit=300):
    with db() as c: return [{'time':t,**json.loads(p)} for t,p in c.execute('SELECT created,payload FROM records WHERE kind=? ORDER BY id DESC LIMIT ?', (kind,limit))]
def active(): return read(STORE/'dataset.json')
def model_meta():
    i=read(STORE/'active_model.json'); return read(MODELS/i/'meta.json') if i else None
def compatible(m,d):return bool(m and d and m['fingerprint']==d['fingerprint'] and m['features']==d['features'] and m['target']==d['target'] and m['group']==d['group'])
def require_data():
    d=active()
    if not d: raise HTTPException(409,'Upload a dataset first.')
    return parse((STORE/'active.csv').read_bytes(),d['target'],d['group'],d['features'])[0],d
def require_model():
    m=model_meta()
    if not compatible(m,active()):raise HTTPException(409,'Train or activate a compatible model first.')
    return joblib.load(MODELS/m['id']/'pipeline.joblib'),m
def ok(data=None):return {'success':True,'data':data}
def fail(e):raise HTTPException(422,str(e)) from e
def upload(raw,name,target,group,features,source):
    with lock:
        if job['state']=='running':raise HTTPException(409,'Training is running; wait before replacing data.')
        try: df,m=parse(raw,target,group,features)
        except ValueError as e:fail(e)
        m.update(filename=Path(name).name,source=source,uploaded=now()); a=analysis(df,m); (STORE/'active.csv').write_bytes(raw);write(STORE/'dataset.json',m);write(STORE/'analysis.json',a);record('activity',{'event':'Dataset loaded: '+m['filename']});return ok(m)
@app.get('/api/health')
def health():return ok({'status':'online','version':app.version})
@app.get('/api/system/status')
def status():return ok({'dataset':active(),'model':model_meta(),'training':dict(job),'history_count':len(history('prediction',100000)),'activity':history('activity',10)})
@app.get('/api/data/status')
def data_status():return ok(active())
@app.get('/api/data/summary')
def summary():return ok(active())
@app.post('/api/data/preview')
@app.post('/api/data/upload')
async def preview(file:UploadFile=File(...),target:str=Form('label'),group:str=Form(''),features:str=Form(''),provenance:str=Form('User-supplied CSV — provenance unverified')):
    if not file.filename or not file.filename.lower().endswith('.csv'):raise HTTPException(422,'Choose a CSV file.')
    raw=await file.read(MAX_BYTES+1)
    try: f=json.loads(features) if features else None
    except Exception as e:fail(e)
    if f is not None and (not isinstance(f,list) or any(not isinstance(x,str) for x in f)):raise HTTPException(422,'Features must be a JSON string array.')
    # Do not certify provenance based on file name. Detect the bundled demo by hash/bytes.
    if raw==(ROOT/'data'/'SYNTHETIC_DEMO.csv').read_bytes():provenance='SYNTHETIC DEMONSTRATION ONLY'
    return upload(raw,file.filename,target,group or None,f,provenance[:300])
@app.post('/api/data/sample')
def sample():return upload((ROOT/'data'/'SYNTHETIC_DEMO.csv').read_bytes(),'SYNTHETIC_DEMO.csv','label','subject_id',None,'SYNTHETIC DEMONSTRATION ONLY')
@app.get('/api/data/sample')
def sample_download():return FileResponse(ROOT/'data'/'SYNTHETIC_DEMO.csv',filename='SYNTHETIC_DEMO.csv')
@app.delete('/api/data/reset')
def reset():
    with lock:
        if job['state']=='running':raise HTTPException(409,'Training running.')
        for n in ['active.csv','dataset.json','analysis.json','active_model.json']:(STORE/n).unlink(missing_ok=True)
        record('activity',{'event':'Dataset reset'});return ok()
@app.get('/api/data/quality')
def quality():
    _,m=require_data(); miss=sum(m['missing'].values())/(m['rows']*len(m['columns'])); dup=m['duplicates']/m['rows']; counts=list(m['classes'].values()); balance=min(counts)/max(counts); score=round(100*(.5*(1-miss)+.25*(1-dup)+.25*balance),1);return ok({'score':score,'missing_fraction':miss,'duplicate_fraction':dup,'class_balance':balance,'method':'50% completeness, 25% uniqueness, 25% min/max class balance; heuristic only','metadata':m})
@app.get('/api/analysis')
def get_analysis(): require_data();return ok(read(STORE/'analysis.json'))
class Training(BaseModel):
    seed:int=Field(42,ge=0,le=2147483647); folds:int=Field(3,ge=2,le=8); test_size:float=Field(.2,ge=.1,le=.4); tune:bool=False; percentile:int=Field(100,ge=20,le=100)
@app.post('/api/train')
def start_train(cfg:Training):
    with lock:
        if job['state']=='running':raise HTTPException(409,'Training already running.')
        df,m=require_data(); job.update(state='running',stage='Preparing data',error=None)
        def worker():
            try:
                pipeline,meta=train(df,m,**cfg.model_dump(),progress=lambda s:job.update(stage=s)); ident=uuid.uuid4().hex[:12];meta.update(id=ident,created=now(),target=m['target'],group=m['group']); folder=MODELS/ident;folder.mkdir();joblib.dump(pipeline,folder/'pipeline.joblib');write(folder/'meta.json',meta);write(STORE/'active_model.json',ident);record('activity',{'event':'Trained '+meta['best']});job.update(state='complete',stage='Saved model',error=None)
            except Exception as e:log.exception('Training failed');job.update(state='failed',stage='Training failed',error=str(e))
        threading.Thread(target=worker,daemon=True).start();return ok(dict(job))
@app.get('/api/train/status')
def train_status():return ok(dict(job))
@app.get('/api/model/status')
def model_status():
    m=model_meta();return ok({'compatible':compatible(m,active()),'model':m})
@app.get('/api/model/performance')
@app.get('/api/model/comparison')
@app.get('/api/explain/global')
def performance():return ok(require_model()[1])
class Input(BaseModel):
    values:dict[str,float]; source:str='manual'; save:bool=True
@app.post('/api/predict')
@app.post('/api/explain/local')
def prediction(inp:Input):
    p,m=require_model()
    try:r=predict(p,m,inp.values)
    except ValueError as e:fail(e)
    if inp.save:record('prediction',{'values':inp.values,'result':r,'input_source':inp.source})
    return ok(r)
@app.post('/api/predict/what-if')
def whatif(inp:Input):
    inp.save=False;return prediction(inp)
@app.get('/api/predictions/history')
def predictions():return ok(history('prediction'))
@app.get('/api/experiments')
def experiments():return ok(sorted([read(p) for p in MODELS.glob('*/meta.json')],key=lambda x:x['created'],reverse=True))
@app.post('/api/experiments/{ident}/activate')
def activate(ident:str):
    with lock:
        if job['state']=='running':raise HTTPException(409,'Training running.')
        if not ident.isalnum():raise HTTPException(404,'Unknown experiment.')
        m=read(MODELS/ident/'meta.json')
        if not compatible(m,active()):raise HTTPException(409,'Experiment incompatible with active dataset.')
        write(STORE/'active_model.json',ident);return ok(m)
@app.get('/api/monitoring/history')
def monitoring():return ok(history('sensor'))
class Sensor(BaseModel):
    values:dict[str,float]; source:str='hardware-window'
@app.post('/api/sensors/data')
def sensor(inp:Sensor):
    if not inp.values or not all(np.isfinite(list(inp.values.values()))):raise HTTPException(422,'Provide finite window-level features.')
    r={'values':inp.values,'input_source':inp.source,'result':None}
    if compatible(model_meta(),active()):
        p,m=require_model()
        try:r['result']=predict(p,m,inp.values)
        except ValueError as e:r['warning']=str(e)
    record('sensor',r);return ok(r)
@app.get('/api/simulator/next')
def simulate():
    p,m=require_model(); rng=np.random.default_rng(); vals={c:float(np.clip(r['mean']+rng.normal(0,r['std']*.5),r['min'],r['max'])) for c,r in m['reference'].items()};return sensor(Sensor(values=vals,source='SIMULATED — demonstration only'))
@app.websocket('/ws/live')
async def live(ws:WebSocket):
    if ws.headers.get('origin') not in (*FRONTEND_ORIGINS,None) and not (ws.headers.get('origin') and __import__('re').fullmatch(RENDER_ORIGIN_REGEX,ws.headers.get('origin'))):await ws.close(code=1008);return
    await ws.accept()
    try:
        while True:
            await ws.send_json(history('sensor',1));await asyncio.sleep(2)
    except (WebSocketDisconnect,RuntimeError):pass
class Event(BaseModel):
    context:str=Field(min_length=1,max_length=200); duration:float=Field(0,ge=0,le=1440)
@app.post('/api/events')
def event(e:Event):record('event',e.model_dump());return ok()
@app.get('/api/events')
def events():return ok(history('event'))
@app.get('/api/baseline')
def baseline():
    rows=[r for r in history('sensor') if r['input_source']=='hardware-window'];return ok({'count':len(rows),'minimum':20,'reference':{c:{'mean':float(np.mean(v)),'std':float(np.std(v))} for c in {k for r in rows for k in r['values']} if len(v:=[r['values'][c] for r in rows if c in r['values']])>=20} if len(rows)>=20 else {},'note':'Descriptive personal reference; not medical normal range. Use only your own hardware session.'})
@app.get('/api/drift')
def drift():
    _,m=require_model(); rows=[r for r in history('sensor') if r['input_source']=='hardware-window' and set(r['values'])==set(m['features'])];out={}
    if len(rows)>=20:
        for c,r in m['reference'].items():
            vals=[x['values'][c] for x in rows];out[c]={'recent_mean':float(np.mean(vals)),'training_mean':r['mean'],'standardized_mean_change':float((np.mean(vals)-r['mean'])/r['std']) if r['std'] else None}
    return ok({'count':len(rows),'minimum':20,'features':out,'note':'Descriptive distribution shift, not measured accuracy loss.'})
@app.get('/api/trends')
def trends():return ok({'predictions':history('prediction'),'events':history('event'),'sensor':history('sensor')})
class Message(BaseModel): text:str=Field(min_length=1,max_length=500)
@app.post('/api/assistant/message')
def assistant(inp:Message):
    t=inp.text.lower(); reply='Try a comfortable short break, or explore Signal Analysis and Explainable AI. Model outputs are research estimates, not a diagnosis.'
    if 'f1' in t or 'accuracy' in t:reply='Macro-F1 averages class F1 scores equally. Model selection uses development cross-validation, not independent test accuracy.'
    elif 'eda' in t:reply='EDA measures skin conductance, which can vary with sweating, motion, environment and sympathetic activity. It is not specific to stress.'
    elif 'sleep' in t:reply='A consistent sleep schedule and a quiet wind-down routine may support wellbeing. This tool does not assess sleep disorders.'
    return ok({'reply':reply,'type':'local rule-based assistant'})
@app.get('/api/reports/{kind}')
def report(kind:str,format:str='pdf'):
    if kind=='dataset':_,payload=require_data()
    elif kind=='model':_,payload=require_model()
    elif kind=='monitoring':payload={'sensor':history('sensor'),'events':history('event'),'predictions':history('prediction')}
    else:raise HTTPException(404,'Unknown report.')
    if format=='json':return StreamingResponse(io.BytesIO(json.dumps(payload,indent=2).encode()),media_type='application/json',headers={'Content-Disposition':f'attachment; filename={kind}.json'})
    if format=='csv':
        rows=payload if isinstance(payload,list) else [{'key':k,'value':json.dumps(v)} for k,v in payload.items()];return StreamingResponse(io.BytesIO(pd.DataFrame(rows).to_csv(index=False).encode()),media_type='text/csv',headers={'Content-Disposition':f'attachment; filename={kind}.csv'})
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4
    import textwrap
    buff=io.BytesIO();c=canvas.Canvas(buff,pagesize=A4);y=790
    for line in ['IntelliStress AI | '+kind.title()+' report',now(),'Research prototype — not a medical diagnosis.','Data source is recorded in the report.']+[s for l in json.dumps(payload,indent=2).splitlines() for s in textwrap.wrap(l,100) or ['']]:
        if y<45:c.showPage();y=790
        c.setFont('Helvetica',9);c.drawString(40,y,line.encode('latin-1','replace').decode('latin-1'));y-=12
    c.save();buff.seek(0);return StreamingResponse(buff,media_type='application/pdf',headers={'Content-Disposition':f'attachment; filename={kind}.pdf'})
@app.delete('/api/history')
def clear_history():
    with db() as c:c.execute('DELETE FROM records')
    return ok()
