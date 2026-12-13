"""Local-first glTF intake, validation, provenance, CAS storage and opt-in transforms."""
from __future__ import annotations
import base64, hashlib, json, os, shutil, struct, subprocess, tempfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

MAX_BUFFER = 2 * 1024**3
COMPONENTS = {5120:1,5121:1,5122:2,5123:2,5125:4,5126:4}
TYPES = {"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4,"MAT2":4,"MAT3":9,"MAT4":16}

class AssetError(ValueError): pass

@dataclass(frozen=True)
class AssetRecord:
    sha256: str
    source_name: str
    media_type: str
    byte_length: int
    license: str
    creator: str
    source_uri: str
    ingested_at_utc: str
    validator: str = "heavenzfire-gltf-validator/1.0"

def fail(message): raise AssetError(message)

def _uri_bytes(uri):
    try:
        head, data = uri.split(",", 1)
        return base64.b64decode(data, validate=True) if ";base64" in head else __import__("urllib.parse", fromlist=["unquote_to_bytes"]).unquote_to_bytes(data)
    except Exception as exc: raise AssetError("malformed data URI") from exc

def _read(path):
    raw = path.read_bytes()
    if path.suffix.lower() != ".glb":
        try: return json.loads(raw.decode("utf-8")), None
        except Exception as exc: raise AssetError("invalid glTF JSON") from exc
    if len(raw)<20: fail("truncated GLB")
    magic, version, total=struct.unpack_from("<4sII",raw)
    if magic!=b"glTF" or version!=2 or total!=len(raw): fail("invalid GLB header/version/length")
    off=12; js=bin_data=None
    while off<len(raw):
        if off+8>len(raw): fail("truncated GLB chunk header")
        size,kind=struct.unpack_from("<I4s",raw,off); off+=8
        if off+size>len(raw): fail("GLB chunk exceeds file length")
        chunk=raw[off:off+size]; off+=size
        if kind==b"JSON":
            if js is not None: fail("duplicate GLB JSON chunk")
            js=chunk
        elif kind==b"BIN\0":
            if bin_data is not None: fail("duplicate GLB BIN chunk")
            bin_data=chunk
    if js is None: fail("GLB has no JSON chunk")
    try: return json.loads(js.decode("utf-8").rstrip(" \t\r\n\0")),bin_data
    except Exception as exc: raise AssetError("invalid GLB JSON chunk") from exc

def validate_gltf(asset_path):
    path=Path(asset_path).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in {".gltf",".glb"}: fail("expected .gltf or .glb file")
    doc, glb_bin=_read(path)
    if not isinstance(doc,dict) or not isinstance(doc.get("asset"),dict) or doc["asset"].get("version")!="2.0": fail("asset.version must be '2.0'")
    arrays=("buffers","bufferViews","accessors","meshes","nodes","scenes","materials","images","textures","skins","animations")
    for key in arrays:
        if key in doc and not isinstance(doc[key],list): fail(f"{key} must be an array")
    buffers=[]
    for i,b in enumerate(doc.get("buffers",[])):
        n=b.get("byteLength") if isinstance(b,dict) else None
        if not isinstance(n,int) or n<0 or n>MAX_BUFFER: fail(f"buffers[{i}].byteLength invalid")
        uri=b.get("uri")
        if uri is None: data=glb_bin if i==0 else None
        elif uri.startswith("data:"): data=_uri_bytes(uri)
        else:
            if "://" in uri or "\\" in uri or uri.startswith("/"): fail(f"unsafe external URI: {uri}")
            rel=PurePosixPath(uri.split("?",1)[0].split("#",1)[0])
            if rel.is_absolute() or any(p in ("..",".","") for p in rel.parts): fail(f"unsafe resource path: {uri}")
            target=(path.parent/Path(*rel.parts)).resolve()
            if path.parent not in target.parents or not target.is_file(): fail(f"missing or escaping buffer resource: {uri}")
            data=target.read_bytes()
        if data is not None and len(data)<n: fail(f"buffer[{i}] shorter than byteLength")
        buffers.append(data)
    views=doc.get("bufferViews",[])
    for i,v in enumerate(views):
        bi,off,n=v.get("buffer"),v.get("byteOffset",0),v.get("byteLength")
        if not isinstance(bi,int) or bi<0 or bi>=len(buffers): fail(f"bufferViews[{i}] buffer out of range")
        if not isinstance(off,int) or off<0 or not isinstance(n,int) or n<0 or off+n>doc["buffers"][bi]["byteLength"]: fail(f"bufferViews[{i}] byte range invalid")
        stride=v.get("byteStride")
        if stride is not None and (not isinstance(stride,int) or not 4<=stride<=252): fail(f"bufferViews[{i}] byteStride invalid")
    accessors=doc.get("accessors",[])
    for i,a in enumerate(accessors):
        ct,typ,count=a.get("componentType"),a.get("type"),a.get("count")
        if ct not in COMPONENTS or typ not in TYPES or not isinstance(count,int) or count<0: fail(f"accessors[{i}] layout invalid")
        vi=a.get("bufferView")
        if vi is None:
            if "sparse" not in a: fail(f"accessors[{i}] missing bufferView/sparse")
            continue
        if not isinstance(vi,int) or vi<0 or vi>=len(views): fail(f"accessors[{i}] bufferView out of range")
        view=views[vi]; elem=COMPONENTS[ct]*TYPES[typ]; stride=view.get("byteStride",elem); start=a.get("byteOffset",0)
        if not isinstance(start,int) or start<0 or (count and start+(count-1)*stride+elem>view["byteLength"]): fail(f"accessors[{i}] exceeds bufferView")
    def idx(x,n,label):
        if not isinstance(x,int) or x<0 or x>=n: fail(f"{label} index out of range")
    for i,m in enumerate(doc.get("meshes",[])):
        for j,p in enumerate(m.get("primitives",[])):
            if not isinstance(p,dict) or not isinstance(p.get("attributes",{}),dict): fail(f"meshes[{i}].primitives[{j}] malformed")
            for semantic,x in p.get("attributes",{}).items(): idx(x,len(accessors),f"primitive attribute {semantic}")
            if "indices" in p: idx(p["indices"],len(accessors),"primitive indices")
            if "material" in p: idx(p["material"],len(doc.get("materials",[])),"primitive material")
    for i,node in enumerate(doc.get("nodes",[])):
        if "mesh" in node: idx(node["mesh"],len(doc.get("meshes",[])),f"nodes[{i}].mesh")
        for child in node.get("children",[]): idx(child,len(doc.get("nodes",[])),f"nodes[{i}].children")
    for i,scene in enumerate(doc.get("scenes",[])):
        for node in scene.get("nodes",[]): idx(node,len(doc.get("nodes",[])),f"scenes[{i}].nodes")
    return {"valid":True,"format":path.suffix[1:].lower(),"buffers":len(buffers),"bufferViews":len(views),"accessors":len(accessors),"meshes":len(doc.get("meshes",[])),"nodes":len(doc.get("nodes",[]))}

def ingest_asset(asset_path, store, *, license, creator, source_uri="", allow_licenses=(), created_at_utc=None):
    source=Path(asset_path).resolve(strict=True); validate_gltf(source)
    if not license.strip() or license.upper() in {"UNKNOWN","UNSPECIFIED","NONE"}: fail("explicit license identifier required")
    if allow_licenses and license not in allow_licenses: fail(f"license {license!r} not allow-listed")
    if not creator.strip(): fail("creator required")
    payload=source.read_bytes(); digest=hashlib.sha256(payload).hexdigest(); root=Path(store).resolve()
    folder=root/"sha256"/digest[:2]; folder.mkdir(parents=True,exist_ok=True); target=folder/digest
    if not target.exists():
        fd,tmp=tempfile.mkstemp(prefix=".ingest-",dir=folder)
        try:
            with os.fdopen(fd,"wb") as stream: stream.write(payload); stream.flush(); os.fsync(stream.fileno())
            os.replace(tmp,target)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
    from datetime import datetime,timezone
    record=AssetRecord(digest,source.name,"model/gltf-binary" if source.suffix.lower()==".glb" else "model/gltf+json",len(payload),license,creator,source_uri,created_at_utc or datetime.now(timezone.utc).isoformat())
    meta=root/"provenance"/(digest+".json"); meta.parent.mkdir(parents=True,exist_ok=True); data=asdict(record)
    if meta.exists():
        old=json.loads(meta.read_text("utf-8"))
        if old.get("license")!=license or old.get("creator")!=creator: fail("conflicting provenance for identical content; manual review required")
    else:
        tmp=meta.with_suffix(".tmp"); tmp.write_text(json.dumps(data,sort_keys=True,indent=2)+"\n",encoding="utf-8"); os.replace(tmp,meta)
    return record

def run_gltf_transform(input_path,output_path,*,executable="gltf-transform",simplify_ratio=None,meshopt=True):
    if simplify_ratio is not None and not 0.01<=simplify_ratio<=1: fail("simplify_ratio must be in [0.01, 1]")
    binary=shutil.which(executable)
    if not binary: fail(f"{executable} not found; install/pin it locally (no network bootstrap)")
    source,target=Path(input_path),Path(output_path); validate_gltf(source); target.parent.mkdir(parents=True,exist_ok=True)
    commands=[]; current=source
    if simplify_ratio is not None:
        lod=target.with_name(target.stem+".lod"+target.suffix)
        commands.append([binary,"simplify",str(current),str(lod),"--ratio",str(simplify_ratio)]); current=lod
    optimize=[binary,"optimize",str(current),str(target)]
    if meshopt: optimize += ["--compress","meshopt"]
    commands.append(optimize)
    try:
        steps=[]
        for cmd in commands:
            subprocess.run(cmd,check=True,capture_output=True,text=True,timeout=900)
            steps.append({"operation":cmd[1],"returncode":0})
        report=validate_gltf(target)
        return {"output":str(target),"validation":report,"steps":steps,"lod_note":"One simplified derivative; runtime LOD selection remains renderer-specific."}
    except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
        target.unlink(missing_ok=True); fail(f"gltf-transform failed: {type(exc).__name__}")
