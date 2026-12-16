import os,shutil,threading,tempfile,subprocess
from pathlib import Path
from fastapi import FastAPI,UploadFile,File,HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from .jobs import create_job,update_job,get_job,list_jobs
from .vision import analyze_video
from .gemini import analyze_with_gemini
BASE=Path(__file__).resolve().parents[2]
UPLOADS=BASE/"uploads"; UPLOADS.mkdir(exist_ok=True)
FRONTEND=BASE/"frontend"; GEMINI_KEY=None
app=FastAPI(title="Football Vision AI",version="1.0.0",description="Advanced football video analysis MVP")
app.mount("/assets",StaticFiles(directory=FRONTEND),name="assets")
@app.get("/")
def home():return FileResponse(FRONTEND/"index.html")
@app.get("/api/health")
def health():return {"status":"ok","version":"0.2.0","gemini_configured":bool(GEMINI_KEY)}
class KeyInput(BaseModel):api_key:str
@app.post("/api/settings/gemini")
def set_gemini(body:KeyInput):
    global GEMINI_KEY
    if len(body.api_key.strip())<15:raise HTTPException(400,"Chave parece inválida.")
    GEMINI_KEY=body.api_key.strip()
    return {"configured":True,"storage":"memory_only"}
@app.delete("/api/settings/gemini")
def clear_gemini():
    global GEMINI_KEY
    GEMINI_KEY=None
    return {"configured":False}
def process(job_id,path):
    try:
        update_job(job_id,status="processing",message="Executando visão computacional")
        report=analyze_video(path,lambda p,m:update_job(job_id,progress=p,message=m))
        update_job(job_id,status="completed",progress=100,message="Análise concluída",report=report)
        if GEMINI_KEY:
            try:
                update_job(job_id,message="Gerando interpretação Gemini")
                ai=analyze_with_gemini(GEMINI_KEY,report,os.getenv("GEMINI_MODEL","gemini-2.5-flash"))
                update_job(job_id,ai_analysis=ai,message="Análise técnica e Gemini concluídas")
            except Exception as e:update_job(job_id,ai_analysis="Falha Gemini: "+str(e))
    except Exception as e:update_job(job_id,status="failed",message="Falha na análise",error=str(e))
@app.post("/api/analyze/upload")
async def upload(file:UploadFile=File(...)):
    suffix=Path(file.filename or "").suffix.lower()
    if suffix not in {".mp4",".mov",".mkv",".avi",".webm",".m4v"}:raise HTTPException(400,"Formato não suportado.")
    max_mb=int(os.getenv("MAX_UPLOAD_MB","1200"))
    job=create_job("upload",file.filename or "video");dest=UPLOADS/(job["id"]+suffix)
    size=0
    with dest.open("wb") as out:
        while chunk:=await file.read(1024*1024):
            size+=len(chunk)
            if size>max_mb*1024*1024:
                out.close();dest.unlink(missing_ok=True);raise HTTPException(413,f"Arquivo excede {max_mb} MB.")
            out.write(chunk)
    threading.Thread(target=process,args=(job["id"],str(dest)),daemon=True).start()
    return {"job_id":job["id"],"status":"queued"}
class LiveInput(BaseModel):
    url:str
    label:str="Fonte ao vivo"
    duration_seconds:int=180
def live_process(job_id,url,seconds):
    tmp=tempfile.NamedTemporaryFile(suffix=".mp4",delete=False);tmp.close()
    try:
        update_job(job_id,status="processing",message="Capturando segmento com FFmpeg")
        p=subprocess.run(["ffmpeg","-y","-i",url,"-t",str(seconds),"-an","-c:v","libx264","-preset","veryfast",tmp.name],capture_output=True,text=True,timeout=seconds+120)
        if p.returncode:raise RuntimeError("FFmpeg falhou ao capturar. Confira a URL, permissões e instalação.")
        process(job_id,tmp.name)
    except Exception as e:update_job(job_id,status="failed",message="Falha na captura",error=str(e))
    finally:
        try:os.unlink(tmp.name)
        except OSError:pass
@app.post("/api/analyze/live")
def live(body:LiveInput):
    if not body.url.startswith(("https://","http://","rtsp://","rtmp://")):raise HTTPException(400,"URL inválida.")
    sec=max(30,min(body.duration_seconds,900));job=create_job("live",body.label)
    threading.Thread(target=live_process,args=(job["id"],body.url,sec),daemon=True).start()
    return {"job_id":job["id"],"status":"queued","capture_duration_seconds":sec}
@app.get("/api/jobs")
def jobs():return list_jobs()
@app.get("/api/jobs/{job_id}")
def job(job_id):
    j=get_job(job_id)
    if not j:raise HTTPException(404,"Análise não encontrada.")
    return j
@app.post("/api/jobs/{job_id}/gemini")
def retry_gemini(job_id):
    j=get_job(job_id)
    if not j or not j.get("report"):raise HTTPException(404,"Relatório concluído não encontrado.")
    if not GEMINI_KEY:raise HTTPException(400,"Configure a chave Gemini primeiro.")
    try:
        result=analyze_with_gemini(GEMINI_KEY,j["report"],os.getenv("GEMINI_MODEL","gemini-2.5-flash"))
        update_job(job_id,ai_analysis=result)
        return {"analysis":result}
    except Exception as e:raise HTTPException(502,str(e))
