from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .homography import COURT_LENGTH, COURT_WIDTH
from .schema import FrameAnalytics, FrameResult, Player

RGB = tuple[int, int, int]


class MasterDraw:
    """Lay out in delivery pixels and rasterize the HUD at twice the resolution."""
    def __init__(self, image):
        self.d = ImageDraw.Draw(image,"RGBA")

    def textlength(self,*args,**kw):
        return self.d.textlength(*args,**kw)/2

    def textbbox(self,xy,*args,**kw):
        return np.array(self.d.textbbox(tuple(2*v for v in xy),*args,**kw))/2

    def text(self,xy,*args,**kw):
        self.d.text(tuple(2*v for v in xy),*args,**kw)

    def line(self,xy,fill=None,width=1):
        self.d.line(tuple(2*v for v in xy),fill=fill,width=2*width)

    def polygon(self,xy,**kw):
        self.d.polygon([(2*x,2*y) for x,y in xy],**kw)

    def ellipse(self,xy,width=1,**kw):
        self.d.ellipse(tuple(2*v for v in xy),width=width*2,**kw)

    def rounded_rectangle(self,xy,radius,**kw):
        self.d.rounded_rectangle(tuple(2*v for v in xy),radius*2,width=2,**kw)


class BroadcastRenderer:
    def __init__(self, config: dict, layout: str, fps: float, source_shape: tuple[int, int]):
        self.config = config
        self.layout = layout
        self.fps = fps
        self.source_shape = source_shape
        if layout == "vertical":
            self.width = config["video"].get("output_width_vertical", 1080)
            self.height = config["video"].get("output_height_vertical", 1920)
            self.broadcast_box = (28, 154, 1024, 576)
            self.court_card = (28, 754, 1024, 820)
            self.court_box = (58, 836, 964, 500)
            self.terminal_box = (28, 1600, 1024, 272)
        else:
            self.width = config["video"].get("output_width_horizontal", 1920)
            self.height = config["video"].get("output_height_horizontal", 1080)
            self.broadcast_box = (40, 132, 1360, 765)
            self.court_card = (1420, 132, 460, 765)
            self.court_box = (1442, 222, 416, 230)
            self.terminal_box = (40, 922, 1840, 118)
        self.team_colors = {
            -1: (145, 158, 175),
            0: tuple(config["render"].get("team_a_color", [0, 240, 255])),
            1: tuple(config["render"].get("team_b_color", [255, 42, 95])),
        }
        self.colors = {
            "background": (5, 9, 18), "panel": (11, 17, 32), "text": (236, 244, 255),
            "muted": (128, 148, 174), "cyan": (0, 240, 255), "emerald": (45, 229, 160),
            "amber": (255, 190, 70), "red": (255, 65, 90), "magenta": (255, 74, 214),
        }
        regular_path = Path(config["render"].get("font_regular", "assets/fonts/Inter.ttf"))
        mono_path = Path(config["render"].get("font_mono", "assets/fonts/JetBrainsMono.ttf"))
        if not regular_path.exists():
            regular_path = Path("/System/Library/Fonts/HelveticaNeue.ttc")
        if not mono_path.exists():
            mono_path = Path("/System/Library/Fonts/Menlo.ttc")
        self.regular_path, self.mono_path = str(regular_path), str(mono_path)
        self.fonts: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
        self.background = self._make_background()
        self.canvas = self.background.resize((2*self.width,2*self.height))
        self.court_cache: Image.Image | None = None
        self.history = []
        self.event_log = []
        self.intro_start = config["render"].get("intro_start_seconds", 0.5)
        self.intro_duration = config["render"].get("intro_seconds", 1.5)
        self.trail_length = config["render"].get("trail_length", 18)


    def font(self, size: int, mono: bool = False) -> ImageFont.FreeTypeFont:
        key = ("mono" if mono else "regular", size)
        if key not in self.fonts:
            font = ImageFont.truetype(self.mono_path if mono else self.regular_path, size*2)
            try:
                font.set_variation_by_axes([550] if mono else [28, 720])
            except (OSError, ValueError):
                pass
            self.fonts[key] = font
        return self.fonts[key]

    def _make_background(self) -> Image.Image:
        y, x = np.mgrid[0:self.height, 0:self.width]
        glow = np.exp(-((x - self.width * 0.12) ** 2 + (y - self.height * 0.06) ** 2) / (self.width * 0.75) ** 2)
        array = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        array[:, :, 0] = 5 + glow * 3
        array[:, :, 1] = 9 + glow * 9
        array[:, :, 2] = 18 + glow * 18
        image = Image.fromarray(array, "RGB")
        draw = ImageDraw.Draw(image, "RGBA")
        spacing = 64 if self.layout == "horizontal" else 54
        for line_x in range(0, self.width, spacing):
            draw.line((line_x, 0, line_x, self.height), fill=(80, 140, 190, 7), width=1)
        for line_y in range(0, self.height, spacing):
            draw.line((0, line_y, self.width, line_y), fill=(80, 140, 190, 7), width=1)
        return image

    @staticmethod
    def _box(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        x, y, w, h = box
        return x, y, x + w, y + h

    def _text(self, draw: ImageDraw.ImageDraw, position: tuple[float, float], text: str, size: int, color: RGB | None = None, mono: bool = False, anchor: str | None = None) -> None:
        draw.text(position, text, font=self.font(size, mono), fill=color or self.colors["text"], anchor=anchor)

    def _floor(self, frame, result):
        """Construct every floor primitive in metres before perspective projection."""
        h, w = frame.shape[:2]
        scale = w/self.source_shape[1]
        transform = np.diag([scale,scale,1]) @ np.linalg.inv(result.homography)
        overlay = frame.copy()
        t = result.timestamp
        progress = np.clip((t-self.intro_start)/self.intro_duration, 0, 1)
        sweep = progress*progress*(3-2*progress)
        scan = int(w*sweep)
        scan_alpha = float(min(1, progress*7, (1-progress)*4))
        cyan = (255, 238, 24)
        mint = (144, 255, 98)
        white = (249, 255, 245)

        def project(points):
            return np.rint(cv2.perspectiveTransform(np.float32(points)[None], transform)[0]).astype(np.int32)

        def line(points, color, thick=3, closed=False):
            cv2.polylines(overlay, [project(points)], closed, color, thick, cv2.LINE_AA)

        theta = np.linspace(0, 2*np.pi, 96)
        unit = np.stack([np.cos(theta), np.sin(theta)], axis=1)
        if scan_alpha:
            # The illuminated portion of the plane follows the scan head.
            for x in np.linspace(0, COURT_LENGTH, 21):
                line([[x, 0], [x, COURT_WIDTH]], cyan, 2)
            for y in np.linspace(0, COURT_WIDTH, 11):
                line([[0,y],[COURT_LENGTH,y]], cyan, 2)
            for x in (5.79, COURT_LENGTH/2, COURT_LENGTH-5.79):
                line([x,7.62]+1.83*unit, white, 3, True)
            for x in (0, COURT_LENGTH):
                inner = 5.79 if x == 0 else COURT_LENGTH-5.79
                line([[x,5.18],[inner,5.18],[inner,10.06],[x,10.06]],white,3,True)
            overlay[:, scan:] = frame[:, scan:]
            cv2.addWeighted(overlay, .74*scan_alpha, frame, 1-.74*scan_alpha, 0, overlay)

        a = result.analytics
        rec = a.recommendation
        handler = next((p for p in result.players if p.track_id == a.ball_handler_id), None)
        m = result.metadata
        if "shell" in m and not scan_alpha:
            points={p.track_id:p.court for p in result.players}
            poly = project(m["shell"])
            pink = self.team_colors[1][::-1]
            cv2.fillConvexPoly(overlay,poly,pink,cv2.LINE_AA)
            cv2.addWeighted(overlay,.16,frame,.84,0,overlay)
            line(m["shell"],(103,62,255),3,True)
            links=overlay.copy()
            for k,j in m["links"]:
                cv2.line(links,*project([points[k],points[j]]),(50,38,101),4,cv2.LINE_AA)
            cv2.addWeighted(links,.173,overlay,.827,0,overlay)
            if "closeout" in m:
                k,j=m["closeout"]
                line([points[k],points[j]],(66,55,255),6+round(3*math.sin(t*19)))
                line(points[j]+unit*(.58+.09*math.sin(19*t)),(65,50,255),5,True)
            if "screen" in m:
                k,j,pulse=m["screen"]
                mid=(points[k]+points[j])/2
                direction=points[j]-points[k]
                direction/=max(.01,np.linalg.norm(direction))
                normal=np.array([-direction[1],direction[0]])
                for sign in [-1,1]:
                    angle=np.linspace(-.93,.93,40)[:,None]
                    arc=mid+(.68+.14*pulse)*(np.sin(angle)*direction+sign*np.cos(angle)*normal)
                    line(arc,(35,142,255),14)
                    line(arc,(163,250,255),6)
        if handler is not None:
            center = rec.end if rec else handler.court
            separation = rec.separation if rec else a.defender_distance or 1
            radius = np.clip(.48 * separation, .72, 1.62)
            zone = center + unit * radius
            tint = mint if rec else cyan
            layer = overlay.copy()
            cv2.fillConvexPoly(layer, project(zone), tint, cv2.LINE_AA)
            cv2.addWeighted(overlay,.78,layer,.22,0,overlay)
            line(zone,tint,4,True)
            line(center+unit*(radius+.075),white,1,True)
        if rec:
            direction = rec.end-rec.start
            distance = np.linalg.norm(direction)
            direction = direction/distance
            normal = np.array([-direction[1],direction[0]])
            stop = distance-.6
            for start in np.arange(.36+(t*1.7)%.54,stop-.22,.54):
                segment = [rec.start+direction*d for d in (start,min(start+.32,stop-.2))]
                line(segment, (56,92,21), 10)
                line(segment, mint, 6)
                line(segment, white, 2)
            tip = rec.start+direction*stop
            line([tip-.36*direction+.19*normal,tip,tip-.36*direction-.19*normal],white,7)
        # Draw a short court-space wake on drives. It remains fixed to the
        # hardwood when the broadcast camera changes heading.
        if handler and handler.speed_kmh>10:
            path = [pt for identity,pt in self.history if identity==handler.track_id]
            if len(path)>3:
                line(path, self.team_colors[handler.team][::-1], 3)
        if handler:
            self.history.append((handler.track_id,handler.court))
            self.history = self.history[-min(9,self.trail_length):]
        else:
            self.history.clear()
        for p in result.players:
            primary = p is handler
            color = self.team_colors[p.team][::-1]
            ring = p.court + unit*(.46 if primary else .34)
            line(ring,(38,24,12),9 if primary else 6,True)
            line(ring,color,6 if primary else 4,True)
            if primary:
                line(p.court + unit*.54, white, 3, True)

        # Suppress graphics over bodies and the broadcast score strip.
        keep = np.full((h,w),255,np.uint8)
        for p in result.players:
            x1,y1,x2,y2 = p.bbox*scale
            cv2.ellipse(keep, (int((x1+x2)/2),int((y1+y2)/2)),
                        (int((x2-x1)*.41),int((y2-y1)*.47)),0,0,360,0,-1)
        # Protect dark foreground officials, heads and fixed feed graphics.
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        foreground = cv2.morphologyEx(cv2.inRange(gray,0,65),cv2.MORPH_OPEN,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(19,19)))
        if "shell" in m:
            foreground[:int(.75*h)] = 0
        cv2.copyTo(np.zeros_like(keep),foreground,keep)
        # The foreground referee crosses the scan and handler in this feed.
        if "possession" in m and "shell" not in m:
            px = int(w*np.interp(result.index,[0,30,60,90,120,150,180,210,235,250,265,280,300,330,360,391],
                                 [81,113,170,219,302,320,283,268,307,324,310,277,235,194,169,163])/960)
            left,right = max(0,px-85),min(w,px+85)
            officials = cv2.inRange(gray[int(.62*h):,left:right],0,145)
            officials = cv2.morphologyEx(officials,cv2.MORPH_CLOSE,np.ones((11,11),np.uint8))
            keep[int(.62*h):,left:right][officials>0] = 0
        if scan_alpha:
            keep[int(.845*h):] = 0
        keep[int(.82*h):,int(.72*w):] = 0
        if "shell" in m:
            keep[int(.86*h):,int(.23*w):int(.77*w)]=0
        cv2.copyTo(frame,cv2.bitwise_not(keep),overlay)
        # A small halo around the bright strokes, with no blur on the camera feed.
        glow = cv2.resize(cv2.subtract(overlay, frame), (w//4,h//4))
        glow = cv2.resize(cv2.GaussianBlur(glow,(7,7),1.6),(w,h))
        output = cv2.addWeighted(overlay,.87,frame,.13,0)
        cv2.addWeighted(output,1,glow,.52,0,output)
        if scan_alpha:
            for dx in range(-55,56):
                col = scan+dx
                if 0 <= col < w:
                    opacity = scan_alpha*(.97 if abs(dx)<3 else .42*math.exp(-abs(dx)/16))
                    output[:,col] = output[:,col]*(1-opacity) + opacity*np.array(white if abs(dx)<2 else cyan)
        if "curve" in m and result.index>=m["shot_start"]:
            start,end=m["shot_start"],m["rim_contact"]
            age=(result.index-end)/self.fps
            path=m["curve"]
            length=round((len(path)-1)*min(1,(result.index-start)/(end-start)))
            piece=np.rint(path[:length+1]*scale).astype(np.int32)
            ink=output.copy()
            if age<.38 and length>2:
                for thickness,tint in [(12,(16,105,241)),(7,(28,203,255)),(3,(194,255,255))]:
                    cv2.polylines(ink,[piece],False,tint,thickness,cv2.LINE_AA)
                cv2.circle(ink,tuple(piece[-1]),18,(138,235,255),3,cv2.LINE_AA)
                fade=min(1.,(.38-age)/.38)
                cv2.addWeighted(ink,fade,output,1-fade,0,ink)
            if m["made"] and age<.85:
                for offset in (0,.23):
                    u=(age-offset)/.58
                    if 0<u<1:
                        r=int((34+90*u)*scale)
                        cv2.ellipse(ink,tuple(np.int32(m["rim"]*scale)),(r,int(.51*r)),0,0,360,
                                    (86,220,255),int(10*(1-u))+1,cv2.LINE_AA)
            bloom=cv2.resize(cv2.subtract(ink,output),(w//4,h//4),interpolation=cv2.INTER_AREA)
            bloom=cv2.GaussianBlur(bloom,(13,13),2.5)
            output=cv2.addWeighted(ink,1,cv2.resize(bloom,(w,h)),1.45,0)
        return output

    def _draw_dashed(self, draw: ImageDraw.ImageDraw, start: tuple[float, float], end: tuple[float, float], color: tuple, width: int = 2, dash: float = 10, gap: float = 7, phase: float = 0.0) -> None:
        vector = np.array(end) - np.array(start)
        length = float(np.linalg.norm(vector))
        if length < 1:
            return
        direction = vector / length
        cursor = -phase % (dash + gap) - (dash + gap)
        while cursor < length:
            left, right = max(cursor, 0.0), min(cursor + dash, length)
            if right > 0:
                a = np.array(start) + direction * left
                b = np.array(start) + direction * right
                draw.line((*a, *b), fill=color, width=width)
            cursor += dash + gap

    def _court_transform(self, points: np.ndarray) -> np.ndarray:
        x, y, w, h = self.court_box
        scale = min(w / COURT_LENGTH, h / COURT_WIDTH)
        offset_x = x + (w - COURT_LENGTH * scale) / 2
        offset_y = y + (h - COURT_WIDTH * scale) / 2
        array = np.asarray(points)
        return array * scale + np.array([offset_x, offset_y])

    def _build_court(self) -> Image.Image:
        scale_factor = 2
        base = self.background.copy().resize((self.width * scale_factor, self.height * scale_factor))
        draw = ImageDraw.Draw(base, "RGBA")
        x, y, w, h = [value * scale_factor for value in self.court_box]
        scale = min(w / COURT_LENGTH, h / COURT_WIDTH)
        ox, oy = x + (w - COURT_LENGTH * scale) / 2, y + (h - COURT_WIDTH * scale) / 2

        def point(a, b):
            return ox + a * scale, oy + b * scale

        line = (133, 183, 211, 150)
        faint = (86, 134, 166, 95)
        draw.rounded_rectangle((x - 12, y - 12, x + w + 12, y + h + 12), radius=20, fill=(6, 17, 31, 220), outline=(118, 192, 224, 40), width=2)
        draw.rectangle((*point(0, 0), *point(COURT_LENGTH, COURT_WIDTH)), outline=line, width=3)
        draw.line((*point(COURT_LENGTH / 2, 0), *point(COURT_LENGTH / 2, COURT_WIDTH)), fill=line, width=3)
        for cx in [COURT_LENGTH / 2]:
            center = point(cx, COURT_WIDTH / 2)
            radius = 1.83 * scale
            draw.ellipse((center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius), outline=line, width=3)
        for left in [True, False]:
            baseline = 0 if left else COURT_LENGTH
            sign = 1 if left else -1
            hoop_x = 1.575 if left else COURT_LENGTH - 1.575
            paint_far = 5.79 if left else COURT_LENGTH - 5.79
            paint_top, paint_bottom = (COURT_WIDTH - 4.88) / 2, (COURT_WIDTH + 4.88) / 2
            paint_corners = [point(baseline, paint_top), point(paint_far, paint_bottom)]
            xs, ys = sorted([corner[0] for corner in paint_corners]), sorted([corner[1] for corner in paint_corners])
            draw.rectangle((xs[0], ys[0], xs[1], ys[1]), outline=line, width=3)
            free_center = point(paint_far, COURT_WIDTH / 2)
            free_radius = 1.8 * scale
            draw.ellipse((free_center[0] - free_radius, free_center[1] - free_radius, free_center[0] + free_radius, free_center[1] + free_radius), outline=faint, width=2)
            radius = 1.22 * scale
            hoop = point(hoop_x, COURT_WIDTH / 2)
            start, end = (270, 90) if left else (90, 270)
            draw.arc((hoop[0] - radius, hoop[1] - radius, hoop[0] + radius, hoop[1] + radius), start, end, fill=line, width=3)
            rim_radius = 0.23 * scale
            draw.ellipse((hoop[0] - rim_radius, hoop[1] - rim_radius, hoop[0] + rim_radius, hoop[1] + rim_radius), outline=(0, 240, 255, 190), width=3)
            corner_y = 0.915
            three_radius = 7.24
            dx = math.sqrt(three_radius ** 2 - (COURT_WIDTH / 2 - corner_y) ** 2)
            arc_join = hoop_x + sign * dx
            draw.line((*point(baseline, corner_y), *point(arc_join, corner_y)), fill=line, width=3)
            draw.line((*point(baseline, COURT_WIDTH - corner_y), *point(arc_join, COURT_WIDTH - corner_y)), fill=line, width=3)
            angles = np.linspace(-math.acos(dx / three_radius), math.acos(dx / three_radius), 60)
            arc_points = [point(hoop_x + sign * three_radius * math.cos(angle), COURT_WIDTH / 2 + three_radius * math.sin(angle)) for angle in angles]
            draw.line(arc_points, fill=line, width=3)
        return base

    def _court(self, image: Image.Image, result: FrameResult) -> None:
        if self.court_cache is None:
            self.court_cache = self._build_court()
        cached_pixels = self.court_cache.crop(tuple(v*2 for v in self._box(self.court_card)))
        image.paste(cached_pixels, (2*self.court_card[0], 2*self.court_card[1]))
        draw = MasterDraw(image)
        x, y, w, _ = self.court_card
        self._text(draw,(x+22,y+19),"SPACE CONTROL",26)
        self._text(draw,(x+w-22,y+23),"VORONOI",19,self.colors["muted"],True,"ra")
        zone_draw = draw
        for player in result.players:
            polygon = result.analytics.voronoi.get(player.track_id)
            if polygon is None or len(polygon) < 3:
                continue
            mapped = self._court_transform(polygon)
            color = self.team_colors.get(player.team, self.colors["cyan"])
            zone_draw.polygon([tuple(point) for point in mapped], fill=(*color, 30), outline=(*color, 78))
        if "shell" in result.metadata:
            hull=self._court_transform(result.metadata["shell"])
            draw.polygon(hull,fill=(255,42,95,32),outline=(255,109,144,200))
        m=result.metadata
        if "flight_xyz" in m and result.index>=m["shot_start"]:
            fraction=min(1,(result.index-m["shot_start"])/(m["rim_contact"]-m["shot_start"]))
            path=m["flight_xyz"]
            first,last=self._court_transform(path[[0,round((len(path)-1)*fraction)],:2])
            self._draw_dashed(draw,first,last,(255,211,100,225),3,7,5)
            px,py=last
            draw.ellipse((px-5,py-5,px+5,py+5),fill=self.colors["amber"])
        recommendation = result.analytics.recommendation
        if recommendation is not None:
            start = tuple(self._court_transform(recommendation.start))
            end = tuple(self._court_transform(recommendation.end))
            self._draw_dashed(draw, start, end, (255, 255, 255, 220), 3, 13, 9, result.timestamp * 35)
            vector = np.array(end) - np.array(start)
            if np.linalg.norm(vector) > 0:
                direction = vector / np.linalg.norm(vector)
                normal = np.array([-direction[1], direction[0]])
                tip = np.array(end)
                arrow = [tip, tip - direction * 15 + normal * 7, tip - direction * 15 - normal * 7]
                draw.polygon([tuple(point) for point in arrow], fill=(255, 255, 255, 240))
        # Repel just the numbered labels in dense screens, leaving Voronoi
        # cells, arrows and the underlying player positions untouched.
        positions = {p.track_id:self._court_transform(p.court) for p in result.players}
        radius = 11 if self.layout == "horizontal" else 17
        low = self._court_transform(np.zeros(2)) + radius
        high = self._court_transform([COURT_LENGTH,COURT_WIDTH]) - radius
        for _ in range(22):
            moved = False
            for i, point in positions.items():
                point[:] = np.clip(point,low,high)
                for j, other in positions.items():
                    if j<=i:
                        continue
                    diff = other-point
                    separation = math.hypot(*diff)
                    if separation < radius*2+1:
                        axis = diff/separation if separation>.001 else np.array([1.,0.])
                        shift = axis*(radius*2+1.5-separation)/2
                        point -= shift
                        other += shift
                        moved = True
            if not moved:
                break
        node_draw = draw
        for player in result.players:
            if player.court is None:
                continue
            px, py = positions[player.track_id]
            color = self.team_colors.get(player.team, self.colors["cyan"])
            active = player.track_id == result.analytics.ball_handler_id
            if active:
                node_draw.ellipse((px-radius-3,py-radius-3,px+radius+3,py+radius+3),outline=(255,255,255,210),width=2)
            node_draw.ellipse((px - radius - 5, py - radius - 5, px + radius + 5, py + radius + 5), fill=(*color, 25))
            node_draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=(*color,255) if active else (7, 16, 29, 245), outline=(*color, 255), width=3 if player.track_id == result.analytics.ball_handler_id else 2)
            self._text(node_draw, (px, py - 1), str(player.track_id), 12 if self.layout == "horizontal" else 16, (7,16,29) if active else color, mono=True, anchor="mm")
        self._court_stats(image, result)

    def _court_stats(self, image, result):
        d = MasterDraw(image)
        x,y,w,h = self.court_card
        vertical = self.layout == 'vertical'
        a = result.analytics
        cyan,red = self.team_colors[0],self.team_colors[1]
        muted,white = (159,183,202), self.colors["text"]
        mint = (109,255,183)
        start = y+615 if vertical else y+388
        val = round(a.control.get(0,0))
        labels = self.config["render"].get("team_names",["A","B"])
        self._text(d,(x+22,start),f"{labels[0]}   {val}%",21,cyan,True,"lm")
        self._text(d,(x+w-22,start),f"{100-val}%   {labels[1]}",21,red,True,"rm")
        left,right = x+22,x+w-22
        split = left+(right-left)*val/100
        d.line((left,start+27,split,start+27),cyan,7)
        d.line((split+4,start+27,right,start+27),red,7)
        values = [
            ("HANDLER SPEED",f"{a.handler_speed_kmh:.1f}" if a.ball_handler_id else "--", "km/h",cyan, a.handler_speed_kmh/25),
            ("DEFENDER GAP",f"{a.defender_distance:.1f}" if a.defender_distance is not None else "--", "m",white,(a.defender_distance or 0)/5),
            ("SHOT QUALITY",f"{a.shot_quality:.0f}" if a.shot_quality is not None else "--", "%",mint,(a.shot_quality or 0)/100)]
        if "curve" in result.metadata:
            shooter=next(p for p in result.players if p.track_id==result.metadata["shooter"])
            gap=min(np.linalg.norm(shooter.court-p.court) for p in result.players if p.team!=shooter.team)
            values[0]=("SHOOTER SPEED",f"{shooter.speed_kmh:.1f}","km/h",cyan,shooter.speed_kmh/25)
            values[1]=("DEFENDER GAP",f"{gap:.1f}","m",white,gap/5)
        for i,(label,value,unit,color,fraction) in enumerate(values):
            if vertical:
                u = x+22+i*333
                v = y+680
                self._text(d,(u,v),label,22,muted,True)
                self._text(d,(u,v+35),value,53,color)
                dx = d.textlength(value,font=self.font(53))
                self._text(d,(u+dx+10,v+58),unit,24,muted,True)
                length = 295
                bar = v+108
            else:
                u,v = x+22,y+464+i*98
                self._text(d,(u,v+20),label,18,muted,True,"lm")
                self._text(d,(right,v+20),value+" "+unit,31,color,False,"rm")
                length = w-44
                bar = v+59
            d.line((u,bar,u+length,bar), (39,59,78),5)
            if fraction:
                d.line((u,bar,u+length*min(1,fraction),bar),color,5)

    def _header(self, image, result):
        d = MasterDraw(image)
        cyan = self.colors["cyan"]
        x = self.broadcast_box[0]
        for i in range(3):
            start = x+16*i
            d.polygon([(start,83),(start+16,40),(start+28,40),(start+12,83)],
                      fill=cyan if i!=1 else (125,251,255))
        self._text(d,(x+78,60),"COURTVISION",44,anchor="lm")
        end = x+78+d.textlength("COURTVISION",font=self.font(44))
        self._text(d,(end+12,60),"PRO",44,cyan,anchor="lm")
        self._text(d,(end+125,62),"// 0.5X  SPEED" if result.index>=result.metadata.get("slow_start",math.inf) else "// CV ENGINE",20,(158,188,204),True,"lm")
        right = self.width-x
        count = len(result.players)
        if self.layout == "horizontal":
            names = self.config["render"].get("team_names",["A","B"])
            self._text(d,(right-236,60),f"{names[0]}  /  {names[1]}      {count:02} TRACKS",22,(158,188,204),True,"rm")
        self._text(d,(right,60),f"00:{result.timestamp:05.2f}",27,self.colors["text"],True,"rm")
        d.line((x,112,right,112),(50,81,102),2)
        ratio = result.index/max(1,result.metadata.get("duration_frames",round(self.fps*14))-1)
        d.line((x,112,x+(right-x)*ratio,112),cyan,3)
        if self.layout=="vertical":
            self._text(d,(x+6,135),"BROADCAST  /  AR",16,self.colors["muted"],True,"lm")
            self._text(d,(right-6,135),f"{count:02} PLAYER TRACKS",16,cyan,True,"rm")

    def _playbook(self,image,result):
        self.event_log.extend(result.analytics.events)
        d = MasterDraw(image)
        x,y,w,h = self.terminal_box
        v = self.layout=="vertical"
        cyan = self.colors["cyan"]
        mint = (109,255,183)
        a = result.analytics
        rec = a.recommendation
        d.rounded_rectangle((x,y,x+w,y+h),18,fill=(10,24,41),outline=(39,62,81))
        m=result.metadata
        if m.get("made"):
            label,descriptor="MAKE   /   +3 PTS","New York  /  wing three"
        elif "shot_start" in m:
            label="WING THREE   /   #02"
            descriptor="Shot in flight" if result.index>=m["shot_start"] else "Catch and shoot"
        elif "screen" in m:
            label,descriptor="HIGH SCREEN","Switch pressure"
        elif rec:
            label = f"OPEN PASS LANE   /   #{rec.target_id:02}"
            descriptor = f"{np.linalg.norm(rec.end-rec.start):.1f} m pass   /   {rec.separation:.1f} m clear"
        elif a.ball_handler_id:
            label = f"BALL HANDLER   /   #{a.ball_handler_id:02}"
            distance = a.defender_distance
            descriptor = "Tight coverage" if distance is not None and distance<1.5 else "Open space" if distance and distance>2.5 else "Close coverage"
        else:
            label,descriptor = "BALL IN FLIGHT","Pass in progress"
        if v:
            self._text(d,(x+24,y+42),label,29,mint if rec else cyan,False,"lm")
            self._text(d,(x+w-24,y+42),descriptor,22,(198,215,231),True,"rm")
            d.line((x+24,y+83,x+w-24,y+83),(42,68,89),2)
        else:
            self._text(d,(x+24,y+37),label,26,mint if rec else cyan,False,"lm")
            self._text(d,(x+24,y+78),descriptor,20,(198,215,231),True,"lm")
            d.line((x+480,y+18,x+480,y+h-18),(42,68,89),2)
        styles = {"pass":("PASS",mint),"open_three":("3PT",self.colors["amber"]),
                  "transition":("BREAK",cyan),"pick_roll":("PICK",self.colors["magenta"]),
                  "make":("MAKE",self.colors["amber"]), "drive":("DRIVE",(255,110,133))}
        for i,event in enumerate(reversed(self.event_log[-3 if v else -2:])):
            left = x+24 if v else x+520
            middle = y+121+i*52 if v else y+35+i*46
            size = 22 if v else 20
            self._text(d,(left,middle),f"00:{event.timestamp:04.1f}",size,(133,160,181),True,"lm")
            badge,color = styles[event.kind]
            bx = left+122
            d.rounded_rectangle((bx,middle-18,bx+103,middle+18),7,fill=(*color,32),outline=(*color,125))
            self._text(d,(bx+52,middle),badge,18,color,True,"mm")
            message = event.message
            self._text(d,(bx+126,middle),message,size,self.colors["text"] if i==0 else (153,180,202),True,"lm")
        if not v:
            self._text(d,(x+w-24,y+36),"COURT SPACING",18,self.colors["muted"],True,"rm")
            self._text(d,(x+w-24,y+79),f"{a.spacing_index:.0f} / 100",26,cyan,True,"rm")

    def _roles(self,image,result):
        m=result.metadata
        if not m.get("roles") and "curve" not in m:
            return
        d=MasterDraw(image)
        left,top,w,h=self.broadcast_box
        scale=w/self.source_shape[1]
        size=18 if self.layout=="vertical" else 21
        gold=(255,206,87)
        occupied=[]
        if "curve" in m:
            made=m["made"]
            quality=round(result.analytics.shot_quality or 0)
            label=f"MAKE · +{m['points']} PTS" if made else f"SHOT QUALITY: {quality}%"
            n=round(size*1.39) if made else size+1
            width=max(w*.214,32+d.textlength(label,font=self.font(n)))
            x,y=left+.151*w,top+.099*h
            rect=(x-width/2,y-26,x+width/2,y+26)
            occupied.append(rect)
            d.rounded_rectangle(rect,12,fill=gold if made else (4,16,30,240),outline=gold)
            self._text(d,(x,y if made else y-4),label,n,(8,19,31) if made else gold,anchor="mm")
            if not made:
                x1,x2=rect[0]+15,rect[2]-15
                d.line((x1,y+15,x2,y+15),(60,68,80),4)
                d.line((x1,y+15,x1+(x2-x1)*quality/100,y+15),gold,4)
        players={p.track_id:p for p in result.players}
        for k,label in m.get("roles",{}).items():
            if label=="CLOSEOUT" and result.index>=m["shot_start"]:
                continue
            player=players[k]
            px,py=player.foot*scale+[left,top]
            above=py-w*(.086+.004*player.court[1])
            color={"HANDLER":self.colors["cyan"],"CLOSEOUT":(255,100,115),
                   "SCREEN":gold,"SCREENER":gold}.get(label,(130,255,187))
            width=d.textlength(label,font=self.font(size))+23
            x=float(np.clip(px,left+width/2+8,left+w-width/2-8))
            y=float(max(top+25,above-28))
            # Keep an open shot label away from nearby faces.
            if label in ("OPEN 3PT","CUTTER"):
                for q in players.values():
                    if q.track_id==k:
                        continue
                    qx,qy=q.foot*scale+[left,top]
                    face=qy-w*(.078+.00375*q.court[1])
                    if abs(qx-x)<width/2+10 and abs(face-y)<28:
                        y=min(y,face-32)
            for offset in (0,-43,-86,43):
                cy=y+offset
                rect=(x-width/2,cy-16,x+width/2,cy+16)
                if rect[1]<top+5 or any(min(b,rect[2])+7>max(a,rect[0]) and
                        min(e,rect[3])+5>max(c,rect[1]) for a,c,b,e in occupied):
                    continue
                occupied.append(rect)
                d.line((x,cy+16,px,max(cy+18,above-3)),(*color,210),2)
                d.rounded_rectangle(rect,10,fill=(5,14,28,225),outline=(*color,220))
                self._text(d,(x,cy),label,size,color,anchor="mm")
                break

    def render(self, frame, result):
        x,y,w,h=self.broadcast_box
        scale=2*w/frame.shape[1]
        floor=self._floor(cv2.resize(frame,(2*w,2*h),interpolation=cv2.INTER_LINEAR),result)
        if result.ball is not None and result.index<result.metadata.get("shot_start",math.inf):
            center=tuple(np.int32(result.ball.center*scale))
            radius=round(24*scale)
            for start in (195,285):
                for color,width in [((32,50,75),6),((68,221,255),3)]:
                    cv2.ellipse(floor,center,(radius,radius),0,start,start+60,color,width,cv2.LINE_AA)
        image=self.canvas.copy()
        image.paste(Image.fromarray(cv2.cvtColor(floor,cv2.COLOR_BGR2RGB)),(2*x,2*y))
        self._roles(image,result)
        self._header(image,result)
        self._court(image,result)
        self._playbook(image,result)
        rgb=cv2.resize(np.asarray(image),(self.width,self.height),interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
