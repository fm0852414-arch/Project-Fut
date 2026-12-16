from threading import Lock
from uuid import uuid4
from datetime import datetime, timezone
_lock=Lock(); _jobs={}
def create_job(source_type,source_name):
    j={"id":str(uuid4()),"source_type":source_type,"source_name":source_name,"status":"queued","progress":0,
       "message":"Na fila","created_at":datetime.now(timezone.utc).isoformat(),"report":None,"error":None,"ai_analysis":None}
    with _lock:_jobs[j["id"]]=j
    return j.copy()
def update_job(job_id,**fields):
    with _lock:
        if job_id in _jobs:_jobs[job_id].update(fields)
def get_job(job_id):
    with _lock:
        j=_jobs.get(job_id)
        return j.copy() if j else None
def list_jobs():
    with _lock:return [j.copy() for j in sorted(_jobs.values(),key=lambda x:x["created_at"],reverse=True)]
