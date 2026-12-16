import os, cv2, time
import numpy as np
from pathlib import Path
from collections import Counter,defaultdict

def _team_colors(crops):
    # Exploratory clustering of shirt-region HSV colors; never treat as verified team identity.
    usable=[]
    for tid, crop in crops.items():
        if crop is None or crop.size==0: continue
        h,w=crop.shape[:2]
        if h<12 or w<8: continue
        shirt=crop[int(h*.18):int(h*.58),int(w*.18):int(w*.82)]
        if shirt.size==0: continue
        hsv=cv2.cvtColor(shirt,cv2.COLOR_BGR2HSV)
        mask=(hsv[:,:,1]>45)&(hsv[:,:,2]>35)
        if np.count_nonzero(mask)<20: continue
        hue=float(np.median(hsv[:,:,0][mask]))
        sat=float(np.median(hsv[:,:,1][mask]))
        usable.append((tid,hue,sat))
    if len(usable)<4:return {}, "Amostra insuficiente para sugerir agrupamento por cor."
    values=np.array([[x[1],x[2]/4] for x in usable],dtype=np.float32)
    criteria=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,0.5)
    _,labels,centers=cv2.kmeans(values,2,None,criteria,5,cv2.KMEANS_PP_CENTERS)
    order=np.argsort(centers[:,0])
    remap={int(order[0]):"Equipe A (cor mais fria/baixa tonalidade)",int(order[1]):"Equipe B (cor mais alta tonalidade)"}
    return {int(item[0]):remap[int(label[0])] for item,label in zip(usable,labels)}, "Agrupamento heurístico por cor; validar visualmente, especialmente em iluminação variável."

def analyze_video(path, progress_callback=None):
    try: from ultralytics import YOLO
    except Exception as e: raise RuntimeError("Ultralytics não instalado; instale requirements.txt") from e
    model=YOLO(os.getenv("YOLO_MODEL","yolo11n.pt"))
    interval=max(.25,float(os.getenv("FRAME_INTERVAL_SECONDS","0.5")))
    cap=cv2.VideoCapture(path)
    if not cap.isOpened():raise RuntimeError("Não foi possível abrir o vídeo.")
    fps=cap.get(cv2.CAP_PROP_FPS) or 25
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration=total/fps if total else 0
    step=max(1,int(fps*interval)); frame_idx=samples=person_dets=ball_dets=0
    counts=[]; track_frames=Counter(); track_points=defaultdict(list); heat=defaultdict(lambda:np.zeros((12,20),dtype=np.int32))
    crops={}; ball_points=[]; started=time.time(); width=height=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        height,width=frame.shape[:2]
        if frame_idx%step==0:
            result=model.track(frame,persist=True,tracker="bytetrack.yaml",verbose=False)[0]
            people=0
            if result.boxes is not None and len(result.boxes):
                boxes=result.boxes; xy=boxes.xyxy.cpu().numpy(); cls=boxes.cls.cpu().numpy().astype(int)
                ids=boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [-1]*len(cls)
                conf=boxes.conf.cpu().numpy() if boxes.conf is not None else [0]*len(cls)
                for box,cid,tid,cf in zip(xy,cls,ids,conf):
                    label=result.names.get(int(cid),"")
                    x1,y1,x2,y2=[int(v) for v in box]
                    cx=float((x1+x2)/2); cy=float((y1+y2)/2)
                    if label=="person":
                        people+=1;person_dets+=1
                        if tid>=0:
                            tid=int(tid);track_frames[tid]+=1
                            nx=max(0,min(.999,cx/max(1,width)));ny=max(0,min(.999,cy/max(1,height)))
                            track_points[tid].append({"t_seconds":round(frame_idx/fps,2),"x_norm":round(nx,4),"y_norm":round(ny,4),"confidence":round(float(cf),3)})
                            heat[tid][min(11,int(ny*12)),min(19,int(nx*20))]+=1
                            # Upper torso crop as color clue.
                            xa=max(0,x1); xb=min(width,x2); ya=max(0,y1); yb=min(height,y2)
                            if xb>xa and yb>ya and tid not in crops:
                                crops[tid]=frame[ya:yb,xa:xb].copy()
                    elif label=="sports ball":
                        ball_dets+=1;ball_points.append({"t_seconds":round(frame_idx/fps,2),"x_norm":round(cx/max(1,width),4),"y_norm":round(cy/max(1,height),4),"confidence":round(float(cf),3)})
            counts.append(people);samples+=1
            if progress_callback and total:progress_callback(min(95,int(frame_idx/total*100)),f"Analisando frame {frame_idx}/{total}")
        frame_idx+=1
    cap.release()
    team_map,team_note=_team_colors(crops)
    players=[]
    for tid,n in track_frames.most_common(60):
        pts=track_points[tid]
        grid=heat[tid]
        players.append({"track_id":tid,"team_color_cluster":team_map.get(tid,"Não classificado"),
          "observed_samples":n,"first_seen_seconds":pts[0]["t_seconds"],"last_seen_seconds":pts[-1]["t_seconds"],
          "positions":pts[:500],"heatmap_12x20":grid.tolist()})
    # Candidate event: abrupt ball coordinate displacement between sampled observations, not a confirmed pass.
    ball_candidates=[]
    for a,b in zip(ball_points,ball_points[1:]):
        dt=b["t_seconds"]-a["t_seconds"]
        if dt>0:
            displacement=((b["x_norm"]-a["x_norm"])**2+(b["y_norm"]-a["y_norm"])**2)**.5
            if displacement>.12:ball_candidates.append({"time_seconds":b["t_seconds"],"type":"rapid_ball_position_change_candidate","normalized_displacement":round(displacement,3)})
    return {"video":Path(path).name,"duration_seconds":round(duration,2),"video_resolution":{"width":width,"height":height},
      "fps_reported_by_container":round(fps,2),"sample_interval_seconds":interval,"sampled_frames":samples,
      "average_detected_people_per_sample":round(float(np.mean(counts)),2) if counts else 0,
      "peak_detected_people_per_sample":max(counts,default=0),"person_detections":person_dets,
      "unique_temporary_track_ids":len(track_frames),"ball_detections":ball_dets,
      "ball_position_samples":ball_points[:1000],"candidate_events":ball_candidates[:100],
      "team_clustering_note":team_note,"players":players,
      "processing_seconds":round(time.time()-started,2),
      "methodology_warning":"Track IDs are temporary, shirt-color grouping is heuristic, ball detection depends on model class. Heatmaps/positions are normalized image coordinates, not calibrated pitch coordinates. No verified passes, possession, distance or speed are reported."}
