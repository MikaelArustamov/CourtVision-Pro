"""Audit rendered text and font coverage in both layouts using a trusted cache."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.renderer import BroadcastRenderer
import pickle
import yaml

def check_labels(mode, data):
    frames=data["results"]
    r=BroadcastRenderer(yaml.safe_load(Path('config.yaml').read_text()),mode,data["fps"],data["source_shape"])
    seen=set()
    issues=[]
    def check(draw, position, text, size, color=None, mono=False, anchor=None):
        font=r.font(size,mono)
        x,y,b,c=draw.textbbox(position,text,font=font,anchor=anchor)
        if x<0 or y<0 or b>r.width or c>r.height:
            issues.append((f.index,'bounds',text))
        for x1,y1,b1,c1,other in boxes:
            if min(b,b1)>max(x,x1) and min(c,c1)>max(y,y1):
                issues.append((f.index,text,other))
        boxes.append((x,y,b,c,text))
        for ch in text:
            if (mono,ch) in seen:
                continue
            seen.add((mono,ch))
            if ch!=' ' and (not font.getmask(ch).getbbox() or bytes(font.getmask(ch))==bytes(font.getmask(chr(0xffff)))):
                issues.append(('missing',ch))
    r._text=check
    img=r.canvas.copy()
    for f in frames:
        boxes=[]
        r._header(img,f)
        r._court(img,f)
        r._playbook(img,f)
        r._roles(img,f)
    print(mode, len(frames),'frames,',len(seen),'glyphs,',len(issues),'issues', issues[:12],flush=True)
    return len(issues)

if __name__=='__main__':
    with open(sys.argv[1],'rb') as source:
        data=pickle.load(source)
    assert sum(check_labels(mode,data) for mode in ('vertical','horizontal'))==0
