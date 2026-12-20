"""Measure showcase outputs against the local, trusted analysis cache."""
import json
import pickle
import sys
from pathlib import Path
import subprocess
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fetch_sample import scene_ranges, probe_video

def validate(path, cache, videos):
    data = pickle.load(cache.open("rb"))
    frames = data["results"]
    n = len(frames)
    direct = sum(f.ball is not None and not f.ball.interpolated for f in frames)
    speed = [f.analytics.handler_speed_kmh for f in frames if f.analytics.ball_handler_id is not None]
    players = [p for f in frames for p in f.players]
    counts = [[sum(p.team==team for p in f.players) for team in (0,1)] for f in frames]
    recs = [f.analytics.recommendation for f in frames if f.analytics.recommendation]
    stats = dict(source=probe_video(path),cuts=len(scene_ranges(path))-1,frames=n,
                 direct_ball=direct, yolo_ball=sum(f.metadata.get("ball_method")=="yolo" for f in frames),
                 colour_ball=sum(f.metadata.get("ball_method")=="colour" for f in frames),
                 covered=sum(f.ball is not None for f in frames),
                 ids=sorted(set(p.track_id for p in players)),
                 duplicate_frames=sum(len({p.track_id for p in f.players}) != len(f.players) for f in frames),
                 full_5v5=counts.count([5,5]),max_team=int(np.max(counts)),
                 outside=sum(not (0<p.court[0]<28.65 and 0<p.court[1]<15.24) for p in players),
                 speed_samples=len(speed),mean=np.mean(speed),median=np.median(speed),peak=max(speed),
                 pass_frames=len(recs))
    print(json.dumps(stats,indent=2,default=float))
    assert all(2.5 <= np.linalg.norm(r.end-r.start) <= 12 and r.separation>2.2 for r in recs)
    assert stats["cuts"] == stats["duplicate_frames"] == stats["outside"] == 0
    assert stats["max_team"] <= 5
    assert all(np.isfinite(f.homography).all() and abs(np.linalg.det(f.homography)) > 1e-12 for f in frames)
    for f in frames:
        for p in f.players:
            point = cv2.perspectiveTransform(p.foot.reshape(1,1,2), f.homography)[0,0]
            assert np.linalg.norm(point-p.court) < .001
    assert all(s>=0 and np.isfinite(s) for s in speed)
    last_frame=frames[-1].metadata
    pivot=last_frame.get("slow_start")
    if pivot:
        assert stats["full_5v5"]==n and stats["ids"]==list(range(1,11))
        assert all(len(f.metadata["links"])==5 for f in frames)
        assert all(p.team==int(p.track_id>5) for p in players)
        assert last_frame["made"] and last_frame["points"]==3
        assert any("screen" in f.metadata for f in frames)
        assert any("closeout" in f.metadata for f in frames)
        start=last_frame["shot_start"]
        end=last_frame["rim_contact"]
        delta=[]
        for f in frames[start:end+1]:
            if f.ball and not f.ball.interpolated:
                curve=f.metadata["curve"]
                k=round((f.index-start)/(end-start)*(len(curve)-1))
                delta.append(float(np.linalg.norm(curve[k]-f.ball.center)))
        print("Matched player samples",sum(p.confidence>0 for p in players),"of",len(players))
        print("Release and rim contact",start,end,"flight observations",len(delta))
        print("Median arc residual in source pixels",np.median(delta))
        print("Screen, closeout, make",*[sum(bool(f.metadata.get(k)) for f in frames)
                                           for k in ("screen","closeout","made")])
        n=len(range(0,pivot,2))+n-pivot
    for video in videos:
        streams=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries",
                   "stream=codec_name,width,height,nb_frames,bit_rate,duration,avg_frame_rate","-of","json",str(video)]))["streams"]
        print(video,streams)
        assert [s["codec_name"] for s in streams]==["h264","aac"]
        assert int(streams[0]["nb_frames"])==n
        assert (streams[0]["width"],streams[0]["height"]) in [(1080,1920),(1920,1080)]
        if pivot:
            assert abs(float(streams[0]["duration"])-n*2/data["fps"])<.04
            assert abs(float(streams[0]["duration"])-float(streams[1]["duration"]))<.06
        cap=cv2.VideoCapture(str(video))
        first=cap.read()[1]
        cap.set(1,n-1)
        last=cap.read()[1]
        error = cv2.absdiff(first,last).mean()
        print("Mean absolute loop error",error)
        assert error < 3
        cap.release()

if __name__=="__main__":
    validate(*map(Path,sys.argv[1:3]),list(map(Path,sys.argv[3:])))
