from .reconstruction import npz_cloud
from .scene import atomic, read_json
from .schema import COLORS

"""Portable orbit viewer, README animation and optional gsplat rasterization."""

import json
import math
import struct
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def mesh_of_ifc(path, triangle_limit=36000):
    import ifcopenshell
    import ifcopenshell.geom

    model = ifcopenshell.open(str(path))
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    meshes = []
    missed = 0
    for product in model.by_type("IfcElement"):
        if product.is_a("IfcOpeningElement") or not product.Representation:
            continue
        try:
            shape = ifcopenshell.geom.create_shape(settings, product)
            verts = np.asarray(shape.geometry.verts).reshape(-1, 3)
            faces = np.asarray(shape.geometry.faces, int).reshape(-1, 3)
            if not len(faces):
                continue
            color = [165, 178, 172]
            mats = shape.geometry.materials
            if mats:
                s = mats[0].diffuse
                color = (
                    np.clip(np.array([s.r(), s.g(), s.b()]) * 255, 0, 255)
                    .astype(int)
                    .tolist()
                )
            meshes.append((verts[faces], np.tile(color, (len(faces), 1))))
        except (RuntimeError, ValueError, AttributeError):
            missed += 1
    if not meshes:
        return None
    tri, colors = [np.concatenate(x) for x in zip(*meshes)]
    idx = np.linspace(0, len(tri) - 1, min(triangle_limit, len(tri)), dtype=int)
    return {
        "tri": tri[idx].round(4).tolist(),
        "colors": colors[idx].tolist(),
        "omitted_products": missed,
        "source_triangles": len(tri),
    }


def gallery_data(out, point_limit=30000, triangle_limit=36000):
    out = Path(out)
    r = read_json(out / "report.json")
    data = {"scene": r["scene"], "caption": r["source"], "layers": {}}
    if "cloud" in r["files"]:
        xyz, rgb, lab = npz_cloud(out / r["files"]["cloud"])
        idx = np.random.default_rng(19).choice(
            len(xyz), min(len(xyz), point_limit), replace=False
        )
        data["xyz"] = xyz[idx].round(4).tolist()
        data["layers"]["RGB points"] = {"rgb": rgb[idx].tolist()}
        if lab.any():
            data["layers"]["Semantic points"] = {"rgb": COLORS[lab[idx]].tolist()}
    for role, title in [
        ("enriched_ifc", "Enriched IFC"),
        ("low_lod_ifc", "Final low-LOD"),
        ("baseline_ifc", "Parametric IFC"),
        ("reconstructed_ifc", "Reconstructed IFC"),
    ]:
        if role in r["files"]:
            mesh = mesh_of_ifc(out / r["files"][role], triangle_limit=triangle_limit)
            if mesh:
                data["layers"][title] = mesh
    return data


def scene_bounds(data):
    arrays = []
    if "xyz" in data:
        arrays.append(np.asarray(data["xyz"]))
    arrays.extend(
        np.asarray(layer["tri"]).reshape(-1, 3)
        for layer in data["layers"].values()
        if "tri" in layer
    )
    xyz = np.concatenate(arrays)
    lo, hi = xyz.min(0), xyz.max(0)
    return (lo + hi) / 2, max(np.linalg.norm(hi - lo), 0.4)


def write_viewer(data, path, max_pixel_ratio=2.5, point_size_px=1.2):
    if not data["layers"]:
        return None
    center, span = scene_bounds(data)
    payload = json.dumps(
        {
            **data,
            "center": center.tolist(),
            "span": float(span),
            "point_size_px": float(point_size_px),
        },
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    page = VIEW_HTML.replace("__PAYLOAD__", payload).replace(
        "__MAX_DPR__", str(float(max_pixel_ratio))
    )
    return atomic(path, lambda p: p.write_text(page, encoding="utf-8"))


def turntable(data, path):
    if not data["layers"]:
        return None
    center, span = scene_bounds(data)
    layers = list(data["layers"].items())
    if len(layers) > 3:
        layers = [*layers[:2], layers[-1]]
    W, H = 320, 275
    frames = []
    try:
        head = ImageFont.truetype("DejaVuSans.ttf", 19)
        small = ImageFont.truetype("DejaVuSans.ttf", 13)
    except OSError:
        head = small = ImageFont.load_default()
    for angle in np.linspace(0.55, 2 * math.pi + 0.55, 36, endpoint=False):
        page = Image.new("RGB", (len(layers) * W, H + 63), "#f6f5f0")
        d = ImageDraw.Draw(page)
        d.text((14, 11), data["scene"].replace("_", " "), font=head, fill="#192b2d")
        d.text((14, 37), data["caption"], font=small, fill="#435353")
        incline = 0.48
        right = np.array([math.cos(angle), math.sin(angle), 0])
        horiz = np.array([math.sin(angle), -math.cos(angle), 0])
        up = np.array([0, 0, 1]) * math.cos(incline) - horiz * math.sin(incline)
        direction = horiz * math.cos(incline) + np.array([0, 0, 1]) * math.sin(incline)

        def project(x):
            return np.column_stack([(x - center) @ right, -(x - center) @ up]) * (
                W * 1.14 / span
            ) + [W / 2, H * 0.46]

        for i, (name, layer) in enumerate(layers):
            tile = Image.new("RGB", (W, H), "#efefe9")
            p = ImageDraw.Draw(tile)
            if "tri" in layer:
                a = np.asarray(layer["tri"])
                c = np.asarray(layer["colors"])
                pos = project(a.reshape(-1, 3)).reshape(-1, 3, 2)
                n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
                n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
                shade = 0.78 + 0.20 * np.abs(n @ np.array([0.45, -0.25, 0.84]))
                for j in np.argsort(a.mean(1) @ direction):
                    p.polygon(
                        [tuple(pt) for pt in pos[j]],
                        fill=tuple((c[j] * shade[j]).astype(int)),
                    )
            else:
                a = np.asarray(data["xyz"])
                c = np.asarray(layer["rgb"])
                pos = project(a).round().astype(int)
                for j in np.argsort(a @ direction):
                    x, y = pos[j]
                    color = tuple(map(int, c[j]))
                    p.rectangle(
                        [int(x) - 1, int(y) - 1, int(x) + 1, int(y) + 1], fill=color
                    )
            p.line([(0, H - 32), (W, H - 32)], fill="#ccd1c9")
            p.text((12, H - 25), name, font=small, fill="#233538")
            page.paste(tile, (i * W, 63))
            if i:
                d.line([(i * W, 63), (i * W, H + 63)], fill="#ccd1c9")
        frames.append(page)
    return atomic(
        path,
        lambda p: frames[0].save(
            p,
            save_all=True,
            append_images=frames[1:],
            duration=105,
            loop=0,
            optimize=True,
        ),
    )


def write_stl(layer, path):
    tri = np.asarray(layer["tri"], np.float32)

    def save(p):
        with p.open("wb") as f:
            f.write(b"AutoRGB2BIM geometry preview, SI metres".ljust(80, b" "))
            f.write(struct.pack("<I", len(tri)))
            for t in tri:
                n = np.cross(t[1] - t[0], t[2] - t[0])
                n /= max(float(np.linalg.norm(n)), 1e-10)
                f.write(struct.pack("<12fH", *n, *t.ravel(), 0))

    return atomic(path, save)


def gsplat_orbit(xyz, rgb, path, views=48, width=960, height=672, sharpness=0.38):
    """Point-seeded isotropic Gaussian visualization. No Gaussian optimization/training."""
    import torch
    from gsplat import rasterization
    from scipy.spatial import cKDTree

    if not torch.cuda.is_available():
        raise RuntimeError("Enable CUDA for gsplat rasterization")
    if len(xyz) < 2:
        raise ValueError("At least two points are needed to initialize splats")
    rng = np.random.default_rng(7)
    pick = rng.choice(len(xyz), min(120000, len(xyz)), replace=False)
    xyz = np.asarray(xyz, np.float32)[pick]
    rgb = np.asarray(rgb)[pick]
    center = (xyz.min(0) + xyz.max(0)) / 2
    extent = max(float(np.linalg.norm(np.ptp(xyz, axis=0))), 0.3)
    local = cKDTree(xyz).query(xyz, k=2)[0][:, 1]
    sigma = np.clip(local * sharpness, extent / 4000, extent / 200).astype(np.float32)

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device="cuda").contiguous()

    means = tensor(xyz)
    colors = tensor(rgb.astype(np.float32) / 255)
    scales = tensor(np.repeat(sigma[:, None], 3, axis=1))
    quats = tensor(np.tile([1, 0, 0, 0], (len(xyz), 1)))
    alpha = tensor(np.full(len(xyz), 0.91))
    K = tensor(
        [
            [
                [width * 1.05, 0, (width - 1) / 2],
                [0, width * 1.05, (height - 1) / 2],
                [0, 0, 1],
            ]
        ]
    )
    frames = []
    with torch.inference_mode():
        for theta in np.linspace(-0.65, 2 * math.pi - 0.65, views, endpoint=False):
            eye = center + extent * 1.42 * np.array(
                [math.sin(theta), -math.cos(theta), 0.50]
            )
            look = (center - eye) / np.linalg.norm(center - eye)
            right = np.cross(look, [0, 0, 1])
            right /= np.linalg.norm(right)
            rotation = np.stack([right, np.cross(look, right), look])
            view = np.eye(4)
            view[:3, :3] = rotation
            view[:3, 3] = -rotation @ eye
            args = (
                means,
                quats,
                scales,
                alpha,
                colors,
                tensor(view[None]),
                K,
                width,
                height,
            )
            # gsplat releases differ on whether a single-camera background is [3] or [1, 3].
            try:
                image, _, _ = rasterization(
                    *args, backgrounds=tensor([0.96, 0.96, 0.94])
                )
            except AssertionError:
                image, _, _ = rasterization(
                    *args, backgrounds=tensor([[0.96, 0.96, 0.94]])
                )
            frames.append(
                Image.fromarray((image[0].clamp(0, 1) * 255).byte().cpu().numpy())
            )
    return atomic(
        path,
        lambda p: frames[0].save(
            p, save_all=True, append_images=frames[1:], duration=110, loop=0
        ),
    )


VIEW_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AutoRGB2BIM · Scene viewer</title>
<style>
:root{font:16px "Inter","Segoe UI",system-ui,sans-serif;color:#172e30;background:#f8f7f2;--line:#cbd3cc;--accent:#125951}*{box-sizing:border-box}body{margin:0}main{max-width:1120px;margin:auto;padding:clamp(12px,3.4vw,44px)}header{display:flex;align-items:end;justify-content:space-between;gap:12px;flex-wrap:wrap;margin:0 0 18px}h1{margin:0;font-size:clamp(27px,4.3vw,48px);letter-spacing:-.05em;font-weight:650}header p{margin:7px 0 0;color:#465b57}button{font:inherit;cursor:pointer;background:#fafaf6;color:#213536;border:1px solid var(--line);border-radius:5px;padding:8px 13px}button:hover,button:focus-visible{border-color:var(--accent)}button[aria-pressed=true]{background:var(--accent);color:white;border-color:var(--accent)}#layers,.tools{display:flex;flex-wrap:wrap;gap:6px}section{border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#eeefe9}#draw{width:100%;height:clamp(300px,59vh,630px);display:block;touch-action:none;cursor:grab;outline-offset:-4px}#draw:active{cursor:grabbing}.bar{padding:12px 14px;display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;border-top:1px solid var(--line);background:#f7f7f1}.note{font-size:.85rem;color:#465852}.tools button{padding:5px 11px}#meta{font-size:.83rem;letter-spacing:.025em;margin-top:11px;color:#425754}#tabname{text-transform:capitalize}kbd{font-family:inherit}@media(max-width:550px){header{align-items:start}.note{display:none}#layers button{font-size:14px;padding:7px 10px}}
</style></head><body><main>
<header><div><h1>AutoRGB2BIM</h1><p><strong id="tabname"></strong> · <span id="subtitle"></span></p></div><nav id="layers" aria-label="Output layers"></nav></header>
<section><canvas id="draw" tabindex="0" aria-label="Interactive 3D scene. Drag or use arrow keys to rotate. Use plus and minus to zoom."></canvas>
<div class="bar"><span class="note">Drag to orbit · Scroll to zoom</span><div class="tools">
<button id="spin" aria-pressed="false">Auto-rotate</button><button id="minus" aria-label="Zoom out">−</button><button id="plus" aria-label="Zoom in">+</button><button id="reset">Reset view</button></div></div></section><p id="meta" aria-live="polite"></p>
</main><script id="scene" type="application/json">__PAYLOAD__</script><script>
"use strict";
const data=JSON.parse(document.getElementById("scene").textContent);
const canvas=document.getElementById("draw"), ctx=canvas.getContext("2d",{alpha:false});
document.getElementById("tabname").textContent=data.scene.replaceAll("_"," ");
document.getElementById("subtitle").textContent=data.caption;
const keys=Object.keys(data.layers);let layer=keys[0],yaw=.55,pitch=.49,zoom=1,spin=false,pointer=null,last=0,queued=false;
const centre=data.center,span=data.span, clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const layers=document.getElementById("layers"),meta=document.getElementById("meta");
function choose(key){layer=key;for(const btn of layers.children)btn.setAttribute("aria-pressed",String(btn.textContent===key));const item=data.layers[key];
meta.textContent=item.tri?item.tri.length.toLocaleString()+" displayed triangles · "+item.source_triangles.toLocaleString()+" source triangles"+(item.omitted_products?" · "+item.omitted_products+" products without a display mesh":""):data.xyz.length.toLocaleString()+" displayed points";invalidate()}
for(const name of keys){let btn=document.createElement("button");btn.textContent=name;btn.onclick=()=>choose(name);layers.appendChild(btn)}
function invalidate(){if(!queued){queued=true;requestAnimationFrame(draw)}}
function draw(t){queued=false;if(spin&&last)yaw+=Math.min(35,t-last)*.00035;last=t;
 const W=canvas.clientWidth,H=canvas.clientHeight,ratio=Math.min(__MAX_DPR__,window.devicePixelRatio||1);
 if(canvas.width!==Math.round(W*ratio)||canvas.height!==Math.round(H*ratio)){canvas.width=Math.round(W*ratio);canvas.height=Math.round(H*ratio)}
 ctx.setTransform(ratio,0,0,ratio,0,0);ctx.fillStyle="#eeefe9";ctx.fillRect(0,0,W,H);
 const S=zoom*Math.min(W*1.12,H*1.42)/span, s=Math.sin(yaw),c=Math.cos(yaw),v=Math.sin(pitch),u=Math.cos(pitch);
 function project(p){let x=p[0]-centre[0],y=p[1]-centre[1],z=p[2]-centre[2],q=x*s-y*c;return [W/2+(x*c+y*s)*S,H*.5-(z*u-q*v)*S,q*u+z*v]}
 const item=data.layers[layer];const col=(rgb,f=1)=>"rgb("+rgb.map(x=>Math.round(x*f)).join(",")+")";
 let marks=[],pointSize=clamp(data.point_size_px||1.2,0.5,6);
 if(item.rgb&&!item.tri){for(let i=0;i<data.xyz.length;i++){const p=project(data.xyz[i]);marks.push({z:p[2],p,c:col(item.rgb[i])})}}
 if(item.tri){
 const bw=canvas.width,bh=canvas.height,image=ctx.createImageData(bw,bh),pix=image.data,depth=new Float32Array(bw*bh);
 depth.fill(-Infinity);
 for(let i=0;i<pix.length;i+=4){pix[i]=238;pix[i+1]=239;pix[i+2]=233;pix[i+3]=255}
 const paint=(x,y,z,c)=>{const i=y*bw+x;if(z<depth[i])return;depth[i]=z;const j=4*i;pix[j]=c[0];pix[j+1]=c[1];pix[j+2]=c[2]};
 if(item.rgb){for(let i=0;i<data.xyz.length;i++){
 const p=project(data.xyz[i]),px=p[0]*ratio,py=p[1]*ratio,r=pointSize*ratio/2;
 for(let y=Math.max(0,Math.floor(py-r));y<=Math.min(bh-1,Math.ceil(py+r));y++)
 for(let x=Math.max(0,Math.floor(px-r));x<=Math.min(bw-1,Math.ceil(px+r));x++)paint(x,y,p[2],item.rgb[i])}}
 for(let i=0;i<item.tri.length;i++){
 const tri=item.tri[i],screen=tri.map(project),[p0,p1,p2]=tri;
 const [a,b,c]=screen.map(p=>[p[0]*ratio,p[1]*ratio,p[2]]);
 const area=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]);if(Math.abs(area)<1e-8)continue;
 const ax=p1[0]-p0[0],ay=p1[1]-p0[1],az=p1[2]-p0[2],bx=p2[0]-p0[0],by=p2[1]-p0[1],bz=p2[2]-p0[2];
 const nx=ay*bz-az*by,ny=az*bx-ax*bz,nz=ax*by-ay*bx,f=.77+.22*Math.abs((nx*.45-ny*.26+nz*.85)/(Math.hypot(nx,ny,nz)||1));
 const shade=item.colors[i].map(v=>v*f);
 const x0=Math.max(0,Math.floor(Math.min(a[0],b[0],c[0]))),x1=Math.min(bw-1,Math.ceil(Math.max(a[0],b[0],c[0])));
 const y0=Math.max(0,Math.floor(Math.min(a[1],b[1],c[1]))),y1=Math.min(bh-1,Math.ceil(Math.max(a[1],b[1],c[1])));
 for(let y=y0;y<=y1;y++){for(let x=x0;x<=x1;x++){
 let u=((b[1]-c[1])*(x+.5-c[0])+(c[0]-b[0])*(y+.5-c[1]))/area;
 let v=((c[1]-a[1])*(x+.5-c[0])+(a[0]-c[0])*(y+.5-c[1]))/area,w=1-u-v;
 if(u>=0&&v>=0&&w>=0)paint(x,y,u*a[2]+v*b[2]+w*c[2],shade)}}}
 ctx.putImageData(image,0,0)}
 else{marks.sort((a,b)=>a.z-b.z);
 for(const m of marks){ctx.fillStyle=m.c;ctx.fillRect(m.p[0]-pointSize/2,m.p[1]-pointSize/2,pointSize,pointSize)}}
 if(spin)invalidate()}
function changeZoom(f){zoom=clamp(zoom*f,.35,4);invalidate()}
function toggleSpin(){spin=!spin;document.getElementById("spin").setAttribute("aria-pressed",String(spin));last=0;invalidate()}
function reset(){yaw=.55;pitch=.49;zoom=1;if(spin)toggleSpin();invalidate()}
canvas.onpointerdown=e=>{pointer=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{if(pointer){yaw+=(e.clientX-pointer[0])*.009;pitch=clamp(pitch+(e.clientY-pointer[1])*.008,-1.32,1.47);pointer=[e.clientX,e.clientY];invalidate()}};
canvas.onpointerup=canvas.onpointercancel=()=>pointer=null;
canvas.addEventListener("wheel",e=>{e.preventDefault();changeZoom(Math.exp(-e.deltaY*.0012))},{passive:false});
canvas.onkeydown=e=>{switch(e.key){case "ArrowLeft":yaw-=.12;break;case "ArrowRight":yaw+=.12;break;case "ArrowUp":pitch=clamp(pitch+.12,-1.32,1.47);break;case "ArrowDown":pitch=clamp(pitch-.12,-1.32,1.47);break;case "+":case "=":changeZoom(1.15);break;case "-":changeZoom(1/1.15);break;case "Home":reset();break;default:return}e.preventDefault();invalidate()};
document.getElementById("spin").onclick=toggleSpin;document.getElementById("plus").onclick=()=>changeZoom(1.2);document.getElementById("minus").onclick=()=>changeZoom(1/1.2);document.getElementById("reset").onclick=reset;
new ResizeObserver(invalidate).observe(canvas);choose(layer);
</script></body></html>"""


def mesh_surface_points(layer, n=60000):
    tris = np.asarray(layer["tri"], dtype=np.float32)
    area = np.linalg.norm(
        np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1
    )
    if area.sum() <= 0:
        raise ValueError("Empty mesh surface")
    rng = np.random.default_rng(31)
    idx = rng.choice(len(tris), size=n, p=area / area.sum())
    pairs = np.sort(rng.uniform(size=(n, 2)), axis=1)
    weights = np.column_stack([pairs[:, 0], pairs[:, 1] - pairs[:, 0], 1 - pairs[:, 1]])
    return (tris[idx] * weights[:, :, None]).sum(1), np.asarray(
        layer["colors"], np.uint8
    )[idx]


def render_optional(
    out, data, enable=False, views=48, width=960, height=672, sharpness=0.38
):
    out = Path(out)
    report = read_json(out / "report.json")

    def good_image(path):
        try:
            with Image.open(path) as im:
                im.verify()
            return True
        except (OSError, ValueError):
            return False

    if "gsplat" in report["files"]:
        path = out / report["files"]["gsplat"]
        if good_image(path):
            return path, "supplied render"
    path = out / f"gaussian_orbit_{width}x{height}_v{views}_s{sharpness:.2f}.gif"
    if good_image(path):
        return path, "run cache"
    if not enable:
        return None, "GPU rendering is disabled"
    try:
        if "cloud" in report["files"]:
            xyz, rgb, _ = npz_cloud(out / report["files"]["cloud"])
        else:
            mesh = next((l for l in data["layers"].values() if "tri" in l), None)
            if mesh is None:
                return None, "No cloud or IFC surface"
            xyz, rgb = mesh_surface_points(mesh)
        return gsplat_orbit(
            xyz, rgb, path, views=views, width=width, height=height, sharpness=sharpness
        ), "point-seeded gsplat"
    except (ImportError, RuntimeError, OSError, ValueError, AssertionError) as err:
        return None, f"Optional renderer unavailable: {err}"
